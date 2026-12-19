"""Metric step fronts in the gravity-levelled chassis frame, x forward, z up."""
import torch


def fronts(x, y, z):
    """Require vertical support in two height bands and reject continuing walls."""
    valid = torch.isfinite(x) & (x > .05) & (x < 2.5) & (y.abs() < .28)
    idx = (x.nan_to_num()*50).long().clamp(0,124)
    def layer(lo, hi):
        a = x.new_zeros(len(x),125)
        a.scatter_add_(1,idx,(valid & (z > lo) & (z < hi)).float())
        return torch.nn.functional.avg_pool1d(a[:,None],5,stride=1,padding=2)[:,0]*5
    def edge(h):
        low = layer(h+.028,h+.085)
        high = layer(h+.105,h+.17)
        wall = layer(h+.255,h+.32)
        score = (low.minimum(high)-wall*.7).clamp_min(0.)
        score = torch.where((wall < .45*low) & (wall < .55*high),score,0.)
        peak, j = score.max(1)
        centers = (torch.arange(125,device=x.device)+.5)*.02
        weights = score * ((centers[None]-centers[j,None]).abs() < .065)
        pos = (weights*centers).sum(1)/weights.sum(1).clamp_min(1.)
        dx = x-pos[:,None]
        foot = valid & (dx>-.28) & (dx<-.045) & ((z-h).abs()<.028)
        top = valid & (dx>.05) & (dx<.45) & ((z-h-.20).abs()<.033)
        face = valid & (dx.abs()<.055) & (z>h+.03) & (z<h+.17)
        wide = ((face & (y<-.07)).sum(1)>65) & ((face & (y>.07)).sum(1)>65)
        ok = (peak>200) & wide & (foot.sum(1)>100)
        if h==0:
            ok &= (top.sum(1)>100)
        return torch.where(ok,pos,torch.inf)
    first, second = edge(0.), edge(.2)
    tread = second-first
    double = (tread>.35)&(tread<1.3)
    return first, torch.where(double,second,torch.inf)


class EdgeTracker:
    """Short-horizon front range, fused from odometry and repeated vertical observations."""
    def __init__(self, ref):
        self.distance = torch.zeros_like(ref)
        self.age = torch.full_like(ref,10.)
        self.count = torch.zeros_like(ref)
        self.second = torch.full_like(ref,torch.inf)

    def step(self, travel, dt, measurement=None):
        self.distance -= travel
        self.second -= travel
        self.age += dt
        if measurement is not None:
            x, x2 = measurement
            valid = torch.isfinite(x)
            agree = (self.age < .45) & ((x-self.distance).abs() < .09)
            fused = torch.where(agree, .65*self.distance+.35*x, x)
            self.distance = torch.where(valid, fused, self.distance)
            self.count = torch.where(valid,torch.where(agree,self.count+1,1.),self.count)
            self.age = torch.where(valid,0.,self.age)
            self.second = torch.where(valid & (~agree | torch.isfinite(x2)), x2, self.second)
        return (self.age < .36) & (self.count >= 3)


def portrait_rays(device):
    """640x480 raw camera, clockwise portrait raster, rays in optical mount axes."""
    import math
    v,u = torch.meshgrid(torch.arange(640,device=device), torch.arange(480,device=device),indexing="ij")
    y = (1.-(u+.5)/240.)*math.tan(math.radians(45.3)/2)
    z = (1.-(v+.5)/320.)*math.tan(math.radians(67.9)/2)
    c,s = math.cos(math.radians(20)),math.sin(math.radians(20))
    return torch.stack([c+s*z,y,-s+c*z],-1).reshape(-1,3)


def depth_scene(origin, direction, rise, double):
    """Render the front and top of each box plus floor. Return axial depth only."""
    ox,oy,oz=origin[:,:,None].unbind(1)
    dx,dy,dz=direction.unbind(-1)
    value=torch.where(dz<0,-oz/dz,torch.inf)
    for start,end,h in [(0.,.8 if double else 1.2,rise[:,None]), *(
            [(.8,2.,2*rise[:,None])] if double else [])]:
        t=(start-ox)/dx
        z=oz+t*dz
        hit=(t>0)&(z>=0)&(z<=h)&((oy+t*dy).abs()<.75)
        value=torch.minimum(value,torch.where(hit,t,torch.inf))
        t=(h-oz)/dz
        x=ox+t*dx
        hit=(t>0)&(x>=start)&(x<=end)&((oy+t*dy).abs()<.75)
        value=torch.minimum(value,torch.where(hit,t,torch.inf))
    valid=(value>=.25)&(value<=2.5)
    return torch.where(valid,(value+.004*torch.randn_like(value)).clamp(.25,2.5),0.)


def metric_front(depth, rays, rotation, lens, height):
    """Only measurements enter this path. Invalid pixels do not vote."""
    direction=rays@rotation.transpose(1,2)
    xyz=direction*depth[...,None]+lens[:,None,:]
    x,y,z=xyz.unbind(-1)
    return fronts(x.masked_fill(depth<=0,0.),y,z+height[:,None])


class RangePilot:
    """30 Hz exposure on the physics clock, 50 Hz decisions. One approach per lane."""
    def __init__(self, env, mode, double):
        self.mode = mode
        self.double = double
        self.rays = portrait_rays(env.device)
        self.track = EdgeTracker(env.speed_ref)
        self.integral = torch.zeros_like(env.speed_ref)
        self.tick = self.exposures = 0
        self.queue = []
        self.log = []

    def capture(self, env):
        from isaaclab.utils.math import matrix_from_quat
        from .terrain_memory import optical_pose
        from .tof_array import leveled_axes
        self.tick += 1
        if self.mode == "off" or (self.tick-1)*30 < self.exposures*200:
            return
        self.exposures += 1
        t = (self.tick-1)/200.
        ref = env.speed_ref
        phase = torch.arange(len(ref),device=ref.device)*.37 + 2*t
        yaw, pitch = .20*phase.sin(), .085*(phase*.7).cos()
        zero = ref.new_tensor([.109489,.044013,.209216])
        r, p = optical_pose(yaw,pitch,zero)
        d = env.robot.data
        rot = matrix_from_quat(d.root_link_quat_w)
        origin = d.root_link_pos_w-env.terrain.env_origins+(rot@p[:,:,None]).squeeze(2)
        depth = depth_scene(origin,self.rays@(rot@r).transpose(1,2),env.rise,self.double)
        # Simulated IMU attitude in the moving mount. Independent offset + slow drift.
        g = -(rot@r)[:,2]
        g = torch.nn.functional.normalize(g+.003*torch.randn_like(g)+.002*phase[:,None].sin(),dim=1)
        state, ok, _ = env._proprioception()
        relative, lens = optical_pose(yaw+.003+.001*t,pitch-.004,zero)
        estimate = leveled_axes(state[:,4:7])
        rr = estimate@relative
        # Shortest rotation correcting predicted gravity with the gimbal IMU.
        a = torch.linalg.cross(
            (rr@g[:,:,None]).squeeze(2),ref.new_tensor([0.,0.,-1.]).expand(len(ref),3))
        corrected = rr + torch.linalg.cross(a[:,None,:].expand_as(rr),rr.transpose(1,2)).transpose(1,2)
        lens = (estimate@lens[:,:,None]).squeeze(2)
        first,second = metric_front(depth,self.rays,corrected,lens,state[:,2])
        first = first.masked_fill(~ok | (first>1.30) | (first<.50),torch.inf)
        self.queue.append((self.tick+7,first+self.integral,second+self.integral))

    def decide(self, env):
        state, ok, twist = env._proprioception()
        v = torch.where(ok,twist[:,0].clamp(-3.,3.),0.)
        travel = v*.02
        self.integral += travel
        obs = None
        while self.queue and self.queue[0][0] <= self.tick:
            _, x, y = self.queue.pop(0)
            obs = (x-self.integral,y-self.integral)
        seen = self.track.step(travel,.02,obs)
        dist = self.track.distance
        if self.mode == "frame":
            seen = torch.isfinite(obs[0]) if obs is not None else torch.zeros_like(seen)
            if obs is not None:
                dist = obs[0]
        # Sweep distances are relative to a virtual marker 267 mm ahead of the base.
        error = dist - (.267+env.request_distance)
        fire = seen & ok & (error<=0.) & (error>-.09) & (v>.4) & (state[:,6]<-.94)
        self.log.append(torch.stack((dist,self.track.second,seen,v,fire),1).cpu())
        return fire, state


class JumpWindow(torch.nn.Module):
    """Rank takeoff distance / tuck duration candidates for the 200 mm skill."""
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3,24),torch.nn.Tanh(),
                                       torch.nn.Linear(24,16),torch.nn.Tanh(),torch.nn.Linear(16,1))

    def forward(self, x):
        speed, distance, hold = x.unbind(-1)
        return self.net(torch.stack(((speed-1.5)/.3,(distance-.47*speed)/.12,
                                    (hold-.70)/.06),-1)).squeeze(-1)

    def choose(self, speeds):
        delta, end = torch.meshgrid(torch.linspace(-.06,.06,13,device=speeds.device),
                                    torch.linspace(.68,.74,7,device=speeds.device),indexing="ij")
        v = speeds[:,None].expand(-1,delta.numel())
        x = torch.stack((v,.47*v+delta.flatten(),end.flatten().expand_as(v)),-1)
        score = self(x)
        return x[torch.arange(len(v),device=v.device),score.argmax(1),1:]
