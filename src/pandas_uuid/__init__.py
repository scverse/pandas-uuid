# SPDX-License-Identifier: MPL-2.0
"""Pandas ExtensionArray / ExtensionDType for UUIDs."""

from __future__ import annotations

import abc
import operator
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from functools import cache, cached_property
from importlib.util import find_spec
from typing import TYPE_CHECKING, Literal, cast, get_args, overload, override
from uuid import UUID

import numpy as np
import pandas as pd
from pandas.api.extensions import ExtensionArray, ExtensionDtype
from pandas.api.indexers import check_array_indexer
from pandas.arrays import ArrowExtensionArray, NumpyExtensionArray
from pandas.core.arrays.numpy_ import NDArrayBackedExtensionArray

from . import _pyarrow as pa
from ._versions import (
    NP_STORAGE_DTYPE,
    VERSIONS,
    arrow_to_void,
    check_version,
    random_values,
)

if TYPE_CHECKING:
    import builtins
    from collections.abc import Callable, Sequence
    from types import FunctionType
    from typing import Self

    import numpy.typing as npt
    from numpy.random import Generator
    from numpy.typing import DTypeLike, NDArray
    from pandas.api.typing.aliases import ArrayLike

    npt._ArrayLikeInt_co = None  # type: ignore  # noqa: PGH003, SLF001

    from pandas._libs.missing import NAType
    from pandas._typing import DtypeObj, ScalarIndexer, SequenceIndexer
    from pandas.arrays import BooleanArray


__all__ = [
    "ArrowUuidArray",
    "BaseUuidArray",
    "UuidArray",
    "UuidDtype",
    "UuidLike",
    "UuidStorage",
]


type UuidStorage = Literal["numpy", "pyarrow"]
"""Supported storage backend for :class:`~pandas_uuid.UuidDtype`."""
type UuidLike = UUID | pa.UuidScalar | bytes | int | str
"""Supported element types when creating a :class:`~pandas_uuid.BaseUuidArray` \
from a sequence.
"""

_DTYPE_STRING_RE = re.compile(r"uuid(?:\[(?P<version>\d+)\])?")


@cache
def _default_storage_kind() -> UuidStorage:
    if find_spec("pyarrow"):
        return "pyarrow"
    return "numpy"


def _to_uuid_numpy(v: UuidLike) -> UUID:
    match v:
        case UUID():
            return v
        case pa.UuidScalar():
            return v.as_py()
        case bytes():
            return UUID(bytes=v)
        case int():
            return UUID(int=v)
        case str():
            return UUID(v)
    msg = f"Unknown type for Uuid: {type(v)} is not in {get_args(UuidLike.__value__)}"
    raise TypeError(msg)


def _to_uuid_pyarrow(v: UuidLike) -> pa.UuidScalar:
    import pyarrow as pa

    match v:
        case pa.UuidScalar():
            return v
        case UUID():
            return pa.scalar(v.bytes, type=pa.uuid())
        case bytes():
            # raises a pa.ArrowInvalid error if not 16 bytes
            return pa.scalar(v, type=pa.uuid())
        case int():
            # raises an OverflowError if v has >128 bits
            return pa.scalar(v.to_bytes(16), type=pa.uuid())
        case str():
            return _to_uuid_pyarrow(UUID(v))
    msg = f"Unknown type for Uuid: {type(v)} is not {get_args(UuidLike.__value__)}"
    raise TypeError(msg)


@dataclass(frozen=True)
class UuidDtype(ExtensionDtype):
    """Pandas extension dtype for UUIDs."""

    # Custom

    storage: UuidStorage = field(default_factory=_default_storage_kind)
    """Storage kind, either ``"numpy"`` or ``"pyarrow"``."""

    version: int | None = None
    """UUID version of the array’s elements, or `None` to not specify one.

    The version determines how the 128 bits are to be interpreted:
    UUIDv7’s leading 48 bits are a Unix timestamp in milliseconds,
    while UUIDv4 is random throughout (see `RFC 9562`_).
    Specifying it constrains both generation and construction.

    .. _RFC 9562: https://datatracker.ietf.org/doc/html/rfc9562#section-4
    """

    def __post_init__(self) -> None:
        """Validate storage kind and version."""
        if self.storage not in {"numpy", "pyarrow"}:
            msg = f"storage must be 'numpy' or 'pyarrow', not {self.storage}"
            raise ValueError(msg)
        if self.version is not None and self.version not in VERSIONS:
            msg = (
                f"version must be None or in "
                f"{VERSIONS.start}–{VERSIONS.stop - 1}, not {self.version}"
            )
            raise ValueError(msg)

    # ExtensionDtype essential API (3 class attrs and methods)

    @cached_property
    @override
    def name(self) -> str:
        """``"uuid"``, or ``"uuid[<version>]"`` if `version` is specified."""
        return "uuid" if self.version is None else f"uuid[{self.version}]"

    @cached_property
    @override
    def type(self) -> builtins.type[UUID]:
        return UUID

    @override
    def construct_array_type(self) -> builtins.type[UuidArray | ArrowUuidArray]:
        return UuidArray if self.storage == "numpy" else ArrowUuidArray

    @override
    @classmethod
    def construct_from_string(cls, string: str) -> Self:
        """Construct from ``"uuid"`` or ``"uuid[<version>]"``.

        The storage kind is not part of the string, i.e. it stays the default one.

        Examples
        --------
        >>> UuidDtype.construct_from_string("uuid[7]").version
        7
        >>> UuidDtype.construct_from_string("uuid").version is None
        True

        """
        if not isinstance(string, str):
            msg = f"'construct_from_string' expects a string, got {type(string)}"
            raise TypeError(msg)
        if (match := _DTYPE_STRING_RE.fullmatch(string)) is None:
            msg = f"Cannot construct a 'UuidDtype' from {string!r}"
            raise TypeError(msg)
        version = cast("str| None", match["version"])
        try:
            return cls(version=None if version is None else int(version))
        except ValueError as e:
            msg = f"Cannot construct a 'UuidDtype' from {string!r}: {e}"
            raise TypeError(msg) from e

    # ExtensionDtype overrides

    index_class = pd.Index  # pandas accesses this from the class

    @cached_property
    @override
    def kind(self) -> Literal["O", "V"]:
        """Return the dtype’s kind.

        Should be `"V"`, but `"O"` is used because of `pandas-dev/pandas#54810`_.

        .. _pandas-dev/pandas#54810: https://github.com/pandas-dev/pandas/issues/54810
        """
        return "O"

    @cached_property
    @override
    def na_value(self) -> NAType:
        """Returns :data:`pandas.NA`, i.e. this dtype has missing value semantics."""
        return pd.NA

    @override
    def _get_common_dtype(self, dtypes: list[DtypeObj]) -> DtypeObj | None:
        """Return the common dtype for e.g. concat (dropping mixed UUID versions)."""
        if any(
            not isinstance(d, UuidDtype) or d.storage != self.storage for d in dtypes
        ):
            return None
        if all(cast("UuidDtype", d).version == self.version for d in dtypes):
            return self
        return replace(self, version=None)

    # IO

    def __from_arrow__(
        self, array: pa.UuidArray | pa.ChunkedArray[pa.UuidScalar]
    ) -> ArrowExtensionArray:
        """PyArrow extension API for :meth:`pyarrow.Array.to_pandas`.

        Incomplete because :meth:`pyarrow.UuidType.to_pandas_dtype`
        does not refer to this (see :ref:`pyarrow:conversion-to-pandas`).

        See :ref:`pyarrow-integration` for an example.
        """
        return ArrowUuidArray(array)


def _concat_dtype(to_concat: Sequence[BaseUuidArray]) -> UuidDtype:
    """Return the common dtype of arrays being concatenated (storage always matches)."""
    dtype = to_concat[0].dtype
    return cast("UuidDtype", dtype._get_common_dtype([x.dtype for x in to_concat]))  # noqa: SLF001


class BaseUuidArray(ExtensionArray, abc.ABC):
    """Base class for :class:`~pandas_uuid.UuidArray` and :class:`~pandas_uuid.ArrowUuidArray`."""  # noqa: E501

    # Non-essential overrides

    @property
    @override
    def shape(self) -> tuple[int, ...]:
        return (len(self),)

    @staticmethod
    @cache
    def _formatter(*, boxed: bool = False) -> Callable[[UuidLike], str]:
        del boxed  # part of the API
        # pandas converts to numpy object array before calling this,
        # so we need to convert it back.
        return lambda b: str(b if pd.isna(b) else _to_uuid_numpy(b))

    @overload
    def astype(self, dtype: DTypeLike, copy: bool = True) -> np.ndarray: ...  # noqa: FBT001, FBT002
    @overload
    def astype(self, dtype: ExtensionDtype, copy: bool = True) -> ExtensionArray: ...  # noqa: FBT001, FBT002
    @overload
    def astype(
        self,
        dtype: DTypeLike | ExtensionDtype,
        copy: bool = True,  # noqa: FBT001, FBT002
    ) -> ArrayLike: ...
    @override
    def astype(self, dtype: DTypeLike | ExtensionDtype, copy: bool = True) -> ArrayLike:
        dtype = pd.api.types.pandas_dtype(dtype)
        if isinstance(dtype, pd.StringDtype):
            return pd.array(self._to_str(dtype.na_value), dtype=dtype)
        if isinstance(dtype, np.dtype) and dtype.kind in {"U", "T"}:
            if hasattr(dtype, "na_object"):
                return self._to_str(dtype.na_object).astype(dtype, copy=False)
            if np.asarray(self.isna()).any():
                msg = f"Cannot convert missing values to {dtype!r}, it has no NA value."
                raise ValueError(msg)
            return self._to_str().astype(dtype, copy=False)
        return super().astype(dtype, copy=copy)

    def _to_str(self, na_value: object = None) -> NDArray[np.object_]:
        """Canonical UUID strings, with `na_value` for missing values."""
        hexed = np.frombuffer(
            self._valid_void().tobytes().hex().encode(), dtype="S1"
        ).reshape(-1, 32)
        dashed = np.insert(hexed, [8, 12, 16, 20], b"-", axis=1)
        strs = dashed.view("S36").ravel().astype("U36")

        if (valid := ~np.asarray(self.isna())).all():
            return strs
        out = np.full(len(self), na_value, dtype=object)
        out[valid] = strs
        return out

    @abc.abstractmethod
    def _valid_void(self) -> NDArray[np.void]:
        """Non-null elements as 16-byte void records."""

    # Custom API

    @classmethod
    @abc.abstractmethod
    def random(
        cls,
        size: int,
        *,
        rng: int | np.random.Generator | None = None,
        dtype: UuidDtype | None = None,
    ) -> Self:
        """Generate an array of random UUIDs.

        Which version is generated comes from ``dtype.version``, defaulting to 4.
        Only versions 4 and 7 can be generated randomly.

        Examples
        --------
        >>> UuidArray.random(2, rng=0)[0].version
        4
        >>> UuidArray.random(2, rng=0, dtype=UuidDtype("numpy", 7))[0].version
        7

        """


class UuidArray(BaseUuidArray, NumpyExtensionArray):
    """Extension array for storing uuid data in a :class:`numpy.ndarray`."""

    # Implementation details and convenience

    _typ = "extension"  # undo numpy extension array hack
    _ndarray: NDArray[np.void]
    _dtype: UuidDtype  # ty: ignore[incompatible-attribute-override]

    def __init__(
        self,
        values: Iterable[UuidLike],
        *,
        copy: bool = False,
        dtype: UuidDtype | None = None,
    ) -> None:
        """Initialize the array from an iterable of UUIDs.

        Constructing from a :type:`UuidStorage` is fast.
        """
        if not isinstance(dtype, UuidDtype | None) or (
            dtype is not None and dtype.storage != "numpy"
        ):
            msg = (
                f"{type(self).__name__!r} only supports `UuidDtype(storage='numpy')`, "
                f"not {dtype}"
            )
            raise ValueError(msg)

        # TODO: implement conversion between storage kinds
        # https://github.com/scverse/pandas-uuid/issues/12

        # we treat object arrays as sequences (we can’t efficiently convert)
        if isinstance(values, np.ndarray) and values.dtype.kind != "O":
            values = values.astype(NP_STORAGE_DTYPE, copy=copy)
        else:
            # TODO: make construction from elements more efficient
            #       (both numpy and pyarrow)
            # https://github.com/scverse/pandas-uuid/issues/2
            values = np.array(
                [_to_uuid_numpy(x).bytes for x in values],
                dtype=NP_STORAGE_DTYPE,
            )

        if values.ndim != 1:
            msg = "Array only supports 1-dimensional arrays"
            raise ValueError(msg)

        if dtype is not None and dtype.version is not None:
            check_version(values, dtype.version)

        NDArrayBackedExtensionArray.__init__(
            self, values, UuidDtype(storage="numpy") if dtype is None else dtype
        )

    # ExtensionArray essential API (11 class attrs and methods)

    @override
    @property
    def dtype(self) -> UuidDtype:  # ty: ignore[incompatible-property-override]
        return self._dtype

    @override
    @classmethod
    def _from_sequence(
        cls,
        scalars: Iterable[UuidLike],
        *,
        dtype: UuidDtype | None = None,
        copy: bool = False,
    ) -> Self:  # ty:ignore[incompatible-method-override]
        return cls(scalars, copy=copy, dtype=dtype)

    @overload
    def __getitem__(self, item: ScalarIndexer) -> UUID: ...
    @overload
    def __getitem__(self, item: SequenceIndexer) -> Self: ...
    @override
    def __getitem__(self, item: ScalarIndexer | SequenceIndexer) -> Self | UUID:  # ty:ignore[incompatible-method-override]
        if isinstance(item, int | np.integer):
            elem = cast("np.void", self._ndarray[item])
            return UUID(bytes=elem.tobytes())
        item = check_array_indexer(self, item)
        return self._simple_new(self._ndarray[item], self.dtype)

    # TODO: def __setitem__(self, index, value)
    # https://github.com/scverse/pandas-uuid/issues/15

    # Some methods are implemented by NumpyExtensionArray:
    # __len__, __eq__, nbytes, take

    @override
    def isna(self) -> NDArray[np.bool_]:
        return np.zeros(len(self), dtype=bool)

    @override
    def _valid_void(self) -> NDArray[np.void]:
        return self._ndarray

    @override
    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:  # ty:ignore[incompatible-method-override]
        if len(to_concat) == 0:
            return cls([])
        values = np.concatenate([x._ndarray for x in to_concat])  # noqa: SLF001
        return cls._simple_new(values, _concat_dtype(to_concat))

    # Helpers

    @override
    @classmethod
    def _simple_new(cls, values: NDArray[np.void], dtype: UuidDtype) -> Self:  # ty:ignore[incompatible-method-override]
        if not isinstance(dtype, UuidDtype) or dtype.storage != "numpy":
            msg = (
                f"{type(cls).__name__!r} only supports `UuidDtype(storage='numpy')`, "
                f"not {dtype}"
            )
            raise ValueError(msg)
        return super()._simple_new(values, dtype=dtype)

    def _from_backing_data(self, values: NDArray[np.void]) -> Self:
        if values.dtype != NP_STORAGE_DTYPE:
            name = type(self).__name__
            msg = (
                f"{name!r} only supports `values.dtype=='{NP_STORAGE_DTYPE}'`, "
                f"not {values.dtype}"
            )
            raise ValueError(msg)
        return super()._from_backing_data(values)

    @override
    def _cmp_method(
        self, other: Sequence[UuidLike] | BaseUuidArray | UuidLike, op: FunctionType
    ) -> BooleanArray:
        if isinstance(other, ArrowUuidArray):
            return NotImplemented  # delegate to it to support NAs
        if isinstance(other, str | bytes) or not isinstance(other, Iterable):
            cmp_target = np.void(_to_uuid_numpy(other).bytes)
        else:
            if not isinstance(other, UuidArray):
                other = cast("UuidArray", pd.array(other, dtype=self.dtype))  # ty:ignore[invalid-argument-type]
            cmp_target = other._ndarray.view(np.void(16))  # noqa: SLF001

        method = getattr(self._ndarray, f"__{op.__name__}__")
        result = method(cmp_target)
        return cast("BooleanArray", pd.array(result, dtype="boolean"))

    # IO

    @overload
    def __arrow_array__(self, type: pa.UuidType | None = None) -> pa.UuidArray: ...
    @overload
    def __arrow_array__[DT: pa.DataType = pa.UuidType](
        self, type: DT
    ) -> pa.Array[pa.Scalar[DT]]: ...
    def __arrow_array__[DT: pa.DataType = pa.UuidType](
        self,
        type: DT | pa.UuidType | None = None,  # noqa: A002
    ) -> pa.Array[pa.Scalar[DT]] | pa.ChunkedArray[pa.Scalar[DT]]:
        """PyArrow extension API for :meth:`pyarrow.Array.from_pandas`.

        See :ref:`pyarrow-integration` for an example
        and :ref:`pyarrow:arrow_array_protocol` for details.
        """
        import pyarrow as pa

        if type is None:
            type = pa.uuid()  # noqa: A001

        return pa.array(self._ndarray, type=type)  # ty:ignore[invalid-explicit-return]

    # Custom API

    @override
    @classmethod
    def random(
        cls,
        size: int,
        *,
        rng: int | Generator | None = None,
        dtype: UuidDtype | None = None,
    ) -> Self:
        if dtype is None:
            dtype = UuidDtype(storage="numpy", version=4)
        values = random_values(size, dtype.version, rng)
        return cls._simple_new(values, dtype)


# `take` differs between our two bases, and pandas is fine with that
class ArrowUuidArray(BaseUuidArray, ArrowExtensionArray):  # ty:ignore[incompatible-method-override]
    """Extension array for storing uuid data in a :class:`pyarrow.ChunkedArray`."""

    _pa_array: pa.ChunkedArray[pa.UuidScalar]  # ty: ignore[incompatible-mutable-override]
    _dtype: UuidDtype  # ty: ignore[incompatible-attribute-override]

    @override
    def _valid_void(self) -> NDArray[np.void]:
        return arrow_to_void(self._pa_array)

    def __init__(
        self,
        values: Iterable[UuidLike | NAType | None]
        | pa.UuidArray
        | pa.ChunkedArray[pa.UuidScalar],
        *,
        dtype: UuidDtype | None = None,
    ) -> None:
        """Initialize the array from an iterable of UUIDs.

        Constructing from a :type:`UuidStorage` is fast.
        """
        if not isinstance(dtype, UuidDtype | None) or (
            dtype is not None and dtype.storage != "pyarrow"
        ):
            msg = (
                f"{type(self).__name__!r} only supports `UuidDtype(storage='pyarrow')`, "  # noqa: E501
                f"not {dtype}"
            )
            raise ValueError(msg)

        import pyarrow as pa

        # TODO: implement conversion between storage kinds
        # https://github.com/scverse/pandas-uuid/issues/12
        if isinstance(values, np.ndarray) and values.dtype.kind != "O":
            raise NotImplementedError

        if isinstance(values, pa.Array | pa.ChunkedArray):
            self._pa_array = (  # ty:ignore[invalid-assignment]
                pa.chunked_array([values.view(pa.uuid())])
                if isinstance(values, pa.Array)
                else values.cast(pa.uuid())
            )
        else:
            # TODO: make construction from elements more efficient
            #       (both numpy and pyarrow)
            # https://github.com/scverse/pandas-uuid/issues/2
            # cast because of https://github.com/apache/arrow/issues/48470
            chunk = cast(
                "pa.Array[pa.UuidScalar]",
                pa.array(
                    [
                        None if pd.isna(x) else _to_uuid_pyarrow(x).cast(pa.binary(16))  # ty:ignore[invalid-argument-type]
                        for x in values
                    ],
                    type=pa.uuid(),
                ),
            )
            self._pa_array = pa.chunked_array([chunk])
        self._dtype = dtype if dtype is not None else UuidDtype("pyarrow")
        if self._dtype.version is not None:
            check_version(arrow_to_void(self._pa_array), self._dtype.version)

    # ExtensionArray essential API (11 class attrs and methods)

    @override
    @property
    def dtype(self) -> UuidDtype:  # ty: ignore[incompatible-property-override]
        return self._dtype

    @override
    @classmethod
    def _from_sequence(
        cls,
        scalars: Iterable[UuidLike],
        *,
        dtype: UuidDtype | None = None,
        copy: bool = False,
    ) -> Self:  # ty:ignore[incompatible-method-override]
        del copy  # part of the API, but underlying array is readonly
        return cls(scalars, dtype=dtype)

    @overload
    def __getitem__(self, item: ScalarIndexer) -> UUID | NAType: ...
    @overload
    def __getitem__(self, item: SequenceIndexer) -> Self: ...
    @override
    def __getitem__(
        self, item: ScalarIndexer | SequenceIndexer
    ) -> Self | UUID | NAType:  # ty:ignore[incompatible-method-override]
        # not SupportsIndex: ndarrays have __index__ too
        if isinstance(item, int | np.integer):
            elem = self._pa_array[operator.index(item)]
            return elem.as_py() if elem.is_valid else self.dtype.na_value

        item = check_array_indexer(self, item)
        match item:
            case slice() if (
                item.step in {1, None}
                and isinstance(item.start, int | None)
                and isinstance(item.stop, int | None)
            ):
                r = range(len(self))[item]
                values = self._pa_array.slice(r.start, r.stop - r.start)
            case slice():
                item = np.array(range(len(self._pa_array))[item])
                values = self._pa_array.take(item)
            case np.ndarray() if item.dtype.kind == "b":
                values = self._pa_array.filter(item)
            case np.ndarray():
                values = self._pa_array.take(item)
            case _:  # pragma: no cover
                msg = f"Unexpected indexer type: {type(item)}"
                raise AssertionError(msg)

        return self._from_pyarrow_array(values)

    # TODO: def __setitem__(self, index, value)
    # https://github.com/scverse/pandas-uuid/issues/15

    # Some APIs are defined in ArrowExtensionArray/OpsMixin:
    # __len__, __eq__, nbytes, isna, take, copy

    @override
    @classmethod
    def _concat_same_type(cls, to_concat: Sequence[Self]) -> Self:
        if len(to_concat) == 0:
            return cls([])
        import pyarrow as pa

        # is there a pa.concat_arrays for chunked ones?
        values = pa.chunked_array(
            [chunk for x in to_concat for chunk in x._pa_array.chunks]  # noqa: SLF001
        )
        return to_concat[0]._from_pyarrow_array(values, _concat_dtype(to_concat))  # noqa: SLF001

    # Helpers

    @override
    def _from_pyarrow_array(
        self,
        pa_array: pa.Array | pa.ChunkedArray,
        dtype: UuidDtype | None = None,
    ) -> Self:
        """Wrap `pa_array` derived from this array, preserving dtype in e.g. `.copy`."""
        import pyarrow as pa

        # https://github.com/zen-xu/pyarrow-stubs/issues/316
        pa_array = cast(
            "pa.Array[pa.UuidScalar] | pa.ChunkedArray[pa.UuidScalar]",
            pa_array.cast(pa.uuid()),
        )
        new = type(self)(pa_array)
        new._dtype = self.dtype if dtype is None else dtype  # noqa: SLF001
        return new

    @override
    def _cmp_method(
        self, other: Sequence[UuidLike] | BaseUuidArray | UuidLike, op: FunctionType
    ) -> BooleanArray:  # ty:ignore[incompatible-method-override]
        import pyarrow as pa
        from pandas.core.arrays.arrow.array import ARROW_CMP_FUNCS

        cmp = ARROW_CMP_FUNCS[op.__name__]
        lhs = self._pa_array.cast(pa.binary(16))
        if isinstance(other, str | bytes) or not isinstance(other, Iterable):
            result = cmp(lhs, _to_uuid_pyarrow(other).cast(pa.binary(16)))
        else:
            if not isinstance(other, ArrowUuidArray):
                other = ArrowUuidArray(other)
            result = cmp(lhs, other._pa_array.cast(pa.binary(16)))
        return cast("BooleanArray", pd.array(result, dtype="boolean"))  # ty:ignore[invalid-argument-type]

    # Custom API

    @override
    @classmethod
    def random(
        cls,
        size: int,
        *,
        rng: int | Generator | None = None,
        dtype: UuidDtype | None = None,
    ) -> Self:
        import pyarrow as pa

        if dtype is None:
            dtype = UuidDtype(storage="pyarrow", version=4)
        # pyarrow’s random generator only does non-NaN floats, we want unbiased
        values = random_values(size, dtype.version, rng)
        # zero-copy: py_buffer keeps `values` alive
        arr = pa.Array.from_buffers(pa.uuid(), size, [None, pa.py_buffer(values)])
        return cls(cast("pa.UuidArray", arr), dtype=dtype)
