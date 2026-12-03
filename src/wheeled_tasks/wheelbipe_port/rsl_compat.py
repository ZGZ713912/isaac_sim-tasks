"""Adapt Isaac Lab observation groups to the RSL-RL 2.3.3 runner interface."""


class WheelbipeRsl233Env:
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    @property
    def episode_length_buf(self):
        return self.wrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.wrapped.episode_length_buf = value

    def get_observations(self):
        observations = self.wrapped.get_observations()
        return observations["policy"], {"observations": {"critic": observations["critic"]}}

    def reset(self):
        observations, extras = self.wrapped.reset()
        return observations["policy"], dict(extras, observations={"critic": observations["critic"]})

    def step(self, actions):
        observations, rewards, dones, extras = self.wrapped.step(actions)
        return (observations["policy"], rewards, dones,
                dict(extras, observations={"critic": observations["critic"]}))
