import unittest

from ndarray import NDArray


class TestNDArray(unittest.TestCase):
    def test_one_dimensional_array(self):
        array = NDArray((4,), fill_value=0)
        array.assign((2,), 15)
        self.assertEqual(array.read((2,)), 15)
        self.assertEqual(array.read((0,)), 0)

    def test_two_dimensional_array(self):
        array = NDArray((2, 3), fill_value=0)
        array.assign((1, 2), 42)
        self.assertEqual(array.read((1, 2)), 42)
        self.assertEqual(array.read((0, 0)), 0)

    def test_three_dimensional_array(self):
        array = NDArray((2, 3, 4), fill_value=-1)
        array.assign((1, 2, 3), 100)
        self.assertEqual(array.read((1, 2, 3)), 100)
        self.assertEqual(array.size, 24)

    def test_shape_and_metadata(self):
        array = NDArray((2, 3, 4))
        self.assertEqual(array.shape, (2, 3, 4))
        self.assertEqual(array.ndim, 3)
        self.assertEqual(array.size, 24)
        self.assertEqual(array._strides, (12, 4, 1))

    def test_wrong_number_of_indices(self):
        array = NDArray((2, 3))
        with self.assertRaises(IndexError):
            array.read((1,))
        with self.assertRaises(IndexError):
            array.assign((1, 2, 0), 5)

    def test_out_of_bounds_index(self):
        array = NDArray((2, 3))
        with self.assertRaises(IndexError):
            array.read((2, 0))
        with self.assertRaises(IndexError):
            array.assign((0, -1), 5)

    def test_invalid_index_type(self):
        array = NDArray((2, 3))
        with self.assertRaises(TypeError):
            array.read((1, "x"))

    def test_invalid_shape(self):
        with self.assertRaises(TypeError):
            NDArray(3)
        with self.assertRaises(ValueError):
            NDArray(())
        with self.assertRaises(ValueError):
            NDArray((2, 0))
        with self.assertRaises(TypeError):
            NDArray((2, 2.5))


if __name__ == "__main__":
    unittest.main()
