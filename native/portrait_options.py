"""Creation controls shared between CLI, Studio and the compiled portrait."""
from dataclasses import asdict, dataclass, fields
import os


@dataclass(frozen=True)
class PortraitOptions:
    cloth_power: int = 70
    cloth_lag: int = 60
    buoyancy: int = 60
    ink: int = 45
    gaze: int = 60
    hair_layers: int = 68

    def __post_init__(self):
        for name,value in asdict(self).items():
            if type(value) is not int or not 0<=value<=100:
                raise ValueError(f"{name} must be an integer between 0 and 100")

    @classmethod
    def from_env(cls, env=None):
        env=os.environ if env is None else env
        return cls(**{f.name:int(env.get("YEOUL_"+f.name.upper(),f.default)) for f in fields(cls)})

    def report(self):
        return asdict(self)
