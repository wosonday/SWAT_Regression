class MappingFuture:

    _registry = {
        "soil": {
            "Af17-1-2a-2": 1,
            "Af18-1a-1024": 1,
            "Af42-1-2b-424": 1,
            "Af59-1-2a-4452": 1,
            "Af60-1-2a-4260": 1,
            "Af61-1-2a-4261": 1,
            "Ag16-2a-4264": 2,
            "Ag17-1-2a-4265": 2,
            "Ag2-1a-4600": 2,
            "Ah22-3c-6204": 3,
            "Ao107-2bc-4267": 4,
            "Ao90-2-3c-4284": 4,
            "Bd15-2a-4630": 5,
            "Bd44-1ab-6352": 5,
            "Fa14-3ab-4486": 6,
            "Fo102-3ab-4491": 7,
            "Fr33-3ab-4494": 8,
            "Gd29-3a-4499": 9,
            "Ge56-3a-4325": 10,
            "I-Af-3c-4348": 11,
            "I-Lc-Bk-c-4383": 11,
            "Lc100-c-4404": 12,
            "Lc101-2a-4405": 12,
            "Lc99-2b-4531": 12,
            "Nd13-3bc-798": 13,
            "Vp64-3a-4588": 14
        },
        "landuse": {
            "AGRL": 1,
            "FRSE": 2,
            "URBN": 3,
            "WATR": 4,
            "WETL": 5
        },
        "soil_texture": {
            "CLAY": 1,
            "CLAY_LOAM": 2,
            "LOAM": 3,
            "SANDY_CLAY_LOAM": 4,
            "SANDY_LOAM": 5
        },
        "hydrologic_group": {
            "C": 1,
            "D": 2
        },
        "slope": {
            "0-10": 1,
            "0-5": 2,
            "10-20": 3,
            "10-9999": 4,
            "15-30": 5,
            "20-9999": 6,
            "30-9999": 7,
            "5-10": 8,
            "5-15": 9
        }
    }

    def __init__(self, mapping_name: str):
        if mapping_name not in self._registry:
            raise ValueError(f"Mapping '{mapping_name}' không tồn tại.")

        self.mapping = self._registry[mapping_name]
        self.reverse_mapping = {v: k for k, v in self.mapping.items()}

    def encode(self, value):
        return self.mapping.get(value)

    def decode(self, value):
        return self.reverse_mapping.get(value)

    def encode_series(self, series):
        return series.map(self.mapping)

    def check_missing(self, series):
        return series[~series.isin(self.mapping.keys())]