from dataclasses import dataclass

N = 256
Q = 3329
ZETA = 17
# 7-layer incomplete NTT scales by 128^-1 mod 3329
INV_128 = 3303
SS_BYTES = 32


@dataclass(frozen=True, slots=True)
class MLKEMParams:
    name: str
    param_id: int
    k: int
    eta1: int
    eta2: int
    du: int
    dv: int

    @property
    def ek_bytes(self) -> int:
        return 384 * self.k + 32

    @property
    def dk_pke_bytes(self) -> int:
        return 384 * self.k

    @property
    def dk_bytes(self) -> int:
        return 768 * self.k + 96

    @property
    def ct_bytes(self) -> int:
        return 32 * (self.du * self.k + self.dv)

    @property
    def ss_bytes(self) -> int:
        return SS_BYTES


ML_KEM_512 = MLKEMParams(name="ML-KEM-512", param_id=1, k=2, eta1=3, eta2=2, du=10, dv=4)
ML_KEM_768 = MLKEMParams(name="ML-KEM-768", param_id=2, k=3, eta1=2, eta2=2, du=10, dv=4)
ML_KEM_1024 = MLKEMParams(name="ML-KEM-1024", param_id=3, k=4, eta1=2, eta2=2, du=11, dv=5)

PARAM_SETS: dict[str, MLKEMParams] = {
    ML_KEM_512.name: ML_KEM_512,
    ML_KEM_768.name: ML_KEM_768,
    ML_KEM_1024.name: ML_KEM_1024,
}

PARAM_BY_ID: dict[int, MLKEMParams] = {
    p.param_id: p for p in PARAM_SETS.values()
}

PARAM_BY_EK_SIZE: dict[int, MLKEMParams] = {
    p.ek_bytes: p for p in PARAM_SETS.values()
}

PARAM_BY_DK_SIZE: dict[int, MLKEMParams] = {
    p.dk_bytes: p for p in PARAM_SETS.values()
}


def resolve_params(params: str | MLKEMParams) -> MLKEMParams:
    if isinstance(params, MLKEMParams):
        return params
    if params in PARAM_SETS:
        return PARAM_SETS[params]
    raise ValueError(f"unsupported parameter set: {params!r}")
