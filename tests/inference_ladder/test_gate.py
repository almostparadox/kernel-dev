import pytest

from ladder import gate


class FakeProps:
    def __init__(self, gb: float) -> None:
        self.total_memory = int(gb * 1024**3)


class FakeCuda:
    def __init__(
        self, name: str = "Tesla T4", cap: tuple[int, int] = (7, 5), gb: float = 16, avail: bool = True
    ) -> None:
        self._n, self._c, self._g, self._a = name, cap, gb, avail

    def is_available(self) -> bool:
        return self._a

    def get_device_name(self, i: int) -> str:
        return self._n

    def get_device_capability(self, i: int) -> tuple[int, int]:
        return self._c

    def get_device_properties(self, i: int) -> FakeProps:
        return FakeProps(self._g)


def test_accepts_t4():
    assert gate.assert_t4(FakeCuda()) == ("Tesla T4", (7, 5))


def test_rejects_cpu_runner():
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        gate.assert_t4(FakeCuda(avail=False))


def test_rejects_non_t4():
    with pytest.raises(RuntimeError, match="unexpected GPU"):
        gate.assert_t4(FakeCuda(name="Tesla P100"))


def test_rejects_wrong_capability():
    with pytest.raises(RuntimeError, match="compute capability"):
        gate.assert_t4(FakeCuda(cap=(6, 0)))


def test_rejects_low_vram():
    with pytest.raises(RuntimeError, match="VRAM"):
        gate.assert_t4(FakeCuda(gb=8))


class FakePropsBytes:
    def __init__(self, total_memory: int) -> None:
        self.total_memory = total_memory


class FakeCudaBytes(FakeCuda):
    """T4 as Kaggle actually reports it: 16 GB decimal, i.e. 14.5 GiB."""

    def __init__(self, total_memory: int = 15608225792) -> None:
        super().__init__()
        self._bytes = total_memory

    def get_device_properties(self, i: int) -> FakePropsBytes:
        return FakePropsBytes(self._bytes)


def test_accepts_real_t4_reported_memory():
    # Regression: 15608225792 bytes is what a Kaggle T4 reports. A 16 GiB
    # threshold rejects it, because 16 GB (decimal) == 14.5 GiB (binary).
    assert gate.assert_t4(FakeCudaBytes()) == ("Tesla T4", (7, 5))
