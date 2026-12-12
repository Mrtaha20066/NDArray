from math import prod


class NDArray:
    def __init__(self, shape, fill_value=None):
        if not isinstance(shape, (tuple, list)):
            raise TypeError("shape must be a tuple or list of positive integers")
        if len(shape) == 0:
            raise ValueError("shape must contain at least one dimension")

        normalized_shape = []
        for dimension in shape:
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise TypeError("each dimension must be an integer")
            if dimension <= 0:
                raise ValueError("each dimension must be greater than zero")
            normalized_shape.append(dimension)

        self._shape = tuple(normalized_shape)
        self._strides = self._calculate_strides(self._shape)
        self._data = [fill_value] * prod(self._shape)

    @staticmethod
    def _calculate_strides(shape):
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return len(self._data)

    def _normalize_indices(self, indices):
        if not isinstance(indices, (tuple, list)):
            raise TypeError("indices must be a tuple or list of integers")
        if len(indices) != self.ndim:
            raise IndexError(
                f"expected {self.ndim} indices, received {len(indices)}"
            )

        normalized = []
        for axis, index in enumerate(indices):
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError(f"index at axis {axis} must be an integer")
            if index < 0 or index >= self._shape[axis]:
                raise IndexError(
                    f"index {index} is out of bounds for axis {axis} "
                    f"with size {self._shape[axis]}"
                )
            normalized.append(index)
        return normalized

    def _offset(self, indices):
        checked = self._normalize_indices(indices)
        return sum(index * stride for index, stride in zip(checked, self._strides))

    def assign(self, indices, value):
        offset = self._offset(indices)
        self._data[offset] = value

    def read(self, indices):
        offset = self._offset(indices)
        return self._data[offset]

    def __repr__(self):
        return (
            f"NDArray(shape={self._shape}, ndim={self.ndim}, "
            f"size={self.size}, data={self._data!r})"
        )
