# GPUComputing
This project use PyOpenCL to run 2D image convolution on a GPU, applying a box blur filter to a grayscale image. It write an OpenCL kernel in C that loops over a filter matrix, computes a weighted pixel sum, and stores results using 1D buffers with y * width + x indexing.
