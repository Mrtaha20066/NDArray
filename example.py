from ndarray import NDArray

array = NDArray((2, 3, 4), fill_value=0)

array.assign((1, 2, 3), 25)

print("Shape:", array.shape)
print("Dimensions:", array.ndim)
print("Number of elements:", array.size)
print("Value at (1, 2, 3):", array.read((1, 2, 3)))
