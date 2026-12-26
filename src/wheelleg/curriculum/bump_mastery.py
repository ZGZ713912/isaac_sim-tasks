"""V37 static collider layout and episode-based small obstacle curriculum."""
import torch


class BumpMastery:
    groups = ("left", "right", "dual")
    metrics = ("episodes", "physical", "strict", "terminated", "pre_stall", "entered",
               "impact", "lift", "mounted", "supported", "fell_after_impact")

    def __init__(self, terrain):
        self.t = terrain
        c = terrain.spec["bump"]
        self.cfg = c["mastery"]
        self.heights = c["lane_heights_m"]
        self.start = c["unlock"]["start_update"]
        self.level = self.streak = 0
        self.last = self.start
        self.mastered_at = None
        self.series_fraction = 0.
        self.quality = 0.
        # Three independent first contacts for each height. Extra slots at 50 mm.
        rank = terrain.rank["bump"].clamp_min(0)
        slots = len(self.heights) + 2
        self.group = rank % 3
        self.level_id = ((rank // 3) % slots).clamp_max(len(self.heights)-1)
        block = rank // (3*slots)
        self.series = (block % 4 == 3)
        self.platform = ~self.series & (block % 4 == 1)
        self.eval_cell = terrain.spec.get("evaluation", {}).get("cell", {})
        if self.eval_cell.get("task") == "bump":
            self.group.fill_(self.groups.index(self.eval_cell.get("contact", "left")))
            layout = self.eval_cell.get("layout", "single")
            self.series.fill_(layout == "series")
            self.platform.fill_(layout == "platform")
            self.quality = 1.
        # The compiled physics observer reads a tensor to avoid specialising on each ramp step.
        self.quality_tensor = terrain.terrain_height.new_tensor(self.quality)
        self.dual = self.group == 2
        lane = terrain.s.mask("bump")
        terrain.terrain_height[lane] = terrain.terrain_height.new_tensor(self.heights)[self.level_id[lane]]
        col = torch.arange(4, device=rank.device)
        self.required = (self.series[:, None] | (col == 0)) & lane[:, None]
        terrain.strip_offsets = (1 - 2*((self.group[:, None]+col) % 2))*c["side_offset_m"]
        terrain.strip_offsets[self.dual] = 0.
        self.length = torch.where(self.dual, self.cfg["dual_width_m"], c["strip_length_m"])
        widths = terrain.strip_widths.new_tensor(c["strip_widths_m"])
        terrain.strip_widths = widths[(block[:, None]+self.level_id[:, None]+col) % len(widths)]
        terrain.strip_widths[self.platform, 0] = self.cfg["platform_length_m"]
        # Per-lane counters avoid atomic reductions and host synchronisation in physics steps.
        self.counts = terrain.terrain_height.new_zeros(len(rank), len(self.metrics))
        self.baseline = torch.zeros_like(self.counts)
        index = self.level_id*3+self.group
        self.partition = (index[None, :] == torch.arange(len(self.heights)*3, device=rank.device)[:, None]).float()

    def limit(self, update):
        return self.heights[self.level] if update >= self.start else 0.

    def sample(self, ids, update):
        t = self.t
        if self.eval_cell.get("task") == "bump":
            t.active[ids] = True
            return
        k = self.level_id[ids]
        # Keep earlier heights as rehearsal. Dormant lanes use the existing flat offset.
        prob = torch.where(k == self.level, 1., .35)
        prob = torch.where(self.series[ids], self.series_fraction, prob)
        t.active[ids] = (update >= self.start) & (k <= self.level) & (t.s.random(len(ids)) < prob)
        difficulty = k.float()/(len(self.heights)-1)
        for field, early, final in ((t.speed, "early_speed_m_s", t.spec["bump"]["speed_range_m_s"]),
                                    (t.s.height, "early_height_m", t.spec["bump"]["height_range_m"])):
            lo, hi = self.cfg[early]
            a, b = final
            low = lo + difficulty*(a-lo)
            high = hi + difficulty*(b-hi)
            if field is t.s.height:
                a, b = self.cfg["final_height_m"]
                low = low + self.series_fraction*(a-low)
                high = high + self.series_fraction*(b-high)
            field[ids] = low + (high-low)*t.s.random(len(ids))

    def finish(self, observer, done, terminated):
        mask = done & self.t.active & self.t.s.mask("bump")
        def complete(flags):
            return (flags | ~self.required).all(1) & ~terminated

        events = (mask, complete(observer.physical), complete(observer.strip_succeeded),
                  terminated, observer.pre_stalled, observer.ever_entered, observer.impacted[:, 0],
                  observer.lift_done[:, 0], observer.best_mount[:, 0] > .2, observer.contacted[:, 0],
                  terminated & observer.impacted.any(1))
        self.counts += torch.stack(events, 1) & mask[:, None]

    def review(self, update):
        if self.eval_cell:
            return
        c = self.cfg
        if self.mastered_at is not None:
            self.series_fraction = min(1., max(0., (update-self.mastered_at)/c["series_ramp_updates"]))
        self.quality = .6*self.level/(len(self.heights)-1) + .4*self.series_fraction
        self.quality_tensor.fill_(self.quality)
        if update < self.last+c["review_updates"] or self.mastered_at is not None:
            return
        self.last = update
        delta = self.counts-self.baseline
        # Only single obstacles promote a level. Early deaths and refusals count as failures.
        rows = (self.partition @ delta).reshape(len(self.heights), 3, -1).cpu()
        n = rows[self.level, :, 0]
        if n.min() < c["min_episodes_per_group"]:
            return
        self.baseline.copy_(self.counts)
        rates = rows / rows[:, :, :1].clamp_min(1)
        r = rates[self.level]
        ok = (r[:, 1].min() >= c["pass_fraction"] and r[:, 3].max() <= c["max_terminated_fraction"]
              and r[:, 4].max() <= c["max_stall_fraction"]
              and (rates[:self.level, :, 1] >= c["retention_fraction"]).all())
        self.streak = self.streak+1 if ok else 0
        if self.streak >= c["required_windows"]:
            self.streak = 0
            if self.level == len(self.heights)-1:
                self.mastered_at = update
            else:
                self.level += 1

    def logs(self, logs):
        logs["BumpCourse/series_activation"] = self.counts.new_tensor(self.series_fraction)
        logs["BumpCourse/quality"] = self.counts.new_tensor(self.quality)
        logs["BumpCourse/streak"] = self.counts.new_tensor(float(self.streak))
        totals = (self.partition @ self.counts).cpu()
        for i, row in enumerate(totals):
            prefix = f"BumpCourse/{round(1000*self.heights[i//3])}mm/{self.groups[i%3]}/"
            for key, value in zip(self.metrics, row):
                logs[prefix+key+"_total"] = value
        for name, lanes in (("single", ~self.series), ("series", self.series)):
            rows = self.counts * (lanes & (self.level_id == len(self.heights)-1))[:, None]
            for key, value in zip(self.metrics, rows.sum(0).cpu()):
                logs[f"BumpCourse/{round(self.heights[-1]*1000)}mm/{name}/{key}_total"] = value

    def state_dict(self):
        return {key: getattr(self, key) for key in
                ("level", "last", "streak", "mastered_at", "counts", "baseline", "quality", "series_fraction")}

    def load_state_dict(self, state):
        for key, value in self.state_dict().items():
            if isinstance(value, torch.Tensor):
                value.copy_(state[key])
            else:
                setattr(self, key, state[key])
        self.quality_tensor.fill_(self.quality)
