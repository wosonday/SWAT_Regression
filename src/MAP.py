class MappingFuture:

    _registry = {
        "soil": {
            'Af17-1-2a-2' : 1,
            'Af18-1a-1024' : 1,
            'Af42-1-2b-424' : 1,
            'Af60-1-2a-4260' : 1,
            'Af61-1-2a-4261' : 1,
            'Af63-3c-4263' : 1,
            'Ag16-2a-4264' : 2,
            'Ag17-1-2a-4265' : 2,
            'Ag2-1a-4600' : 2,
            'Ah22-3c-6204' : 3,
            'Ao107-2bc-4267' : 4,
            'Ao90-2-3c-4284' : 4,
            'Bd15-2a-4630' : 5,
            'Fa14-3ab-4486' : 6,
            'Fo102-3ab-4491' : 7,
            'Fr33-3ab-4494' : 8,
            'Fx21-2ab-594' : 8,
            'Gd29-3a-4499' : 9,
            'Ge55-3a-4324' : 10,
            'Ge56-3a-4325' : 10,
            'I-Af-3c-4348' : 11,
            'I-Lc-Bk-c-4383' : 11,
            'Jc55-2ab-4391' : 11,
            'Je72-2a-4393' : 11,
            'Je73-3a-4522' : 11,
            'Jt13-3a-4396' : 11,
            'Jt14-3a-4527' : 11,
            'Lc100-c-4404' : 12,
            'Lc99-2b-4531' : 12,
            'Lc101-2a-4405' : 12,
            'Nd13-3bc-798' : 13,
            'Od21-a-4552' : 13,
            'Re83-1ab-4416' : 13,
            'Vp64-3a-4588' : 14,
            'Vp66-3a-4427' : 14,
        },
        "landuse": {
            "AGRL": 1,
            "BARR": 1,
            "FRSE": 2,
            "WETL": 3,
            "URBN": 4,
            "WATR": 5
        },
        "landuse_esa": {
            1 : 1,
            5 : 1,
            2 : 2,
            3 : 3,
            4 : 4,
            6 : 5
        },
        "soil_texture": {
            "CLAY": 1,
            "CLAY_LOAM": 2,
            "LOAM": 3,
            "SANDY_CLAY_LOAM": 4,
            "SANDY_LOAM": 5
        },
        "hydrologic_group": {
            "A": 1,
            "B": 2,
            "C": 3,
            "D": 4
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