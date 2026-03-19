import numpy as np
from time import time
from PIL import Image
import pyopencl as cl

import os
os.environ["PYOPENCL_CTX"] = "0"
os.environ["PYOPENCL_COMPILER_OUTPUT"] = "1"

#----------------------------------------------------
# Helper functions to read and display an image

# Function to read image from file and convert to grayscale numpy array
def read_image(file_path):
    
    # Open the image file
    img = Image.open(file_path).convert('L')  # Convert to grayscale
    # Convert the image to a numpy array
    img_array = np.array(img, dtype=np.float32)
    return img_array

# Function to display numpy array as image
def display_image(image_array):
   
    # Convert the numpy array to an image
    img = Image.fromarray(np.uint8(image_array))
    # Display the image
    img.show()
    

#----------------------------------------------------
# Python program to perform image convolution
# Using pure python and no opencl
def convolve2d(image, filter):

    # Get the dimensions of the image and filter
    image_height, image_width = image.shape
    filter_height, filter_width = filter.shape

    # Calculate the padding sizes
    pad_height = filter_height // 2
    pad_width = filter_width // 2

    # Pad the image with zeros on all sides
    padded_image = np.pad(image, ((pad_height, pad_height), (pad_width, pad_width)), mode='constant', constant_values=0)
    #print("Padded Image:\n", padded_image)

    # Create an output array to store the convolved image
    output = np.zeros_like(image)

    # Perform the convolution operation
    for i in range(image_height):
        for j in range(image_width):
            # Extract the region of interest
            # This works because we padded the image, so (i,j) in the original or output image
            # is the same as the upper left corner of where the filter would be placed
            # around (i,j) in the padded image.
            # That is, everything got shifted right and down by filtersize/2 in the padded image
            region = padded_image[i:i + filter_height, j:j + filter_width]

            # Perform element-wise multiplication and sum the result
            output[i, j] = np.sum(region * filter)

    return output

#----------------------------------------------------
# function to convolve image using opencl
def convolve2d_opencl(image, filter):
    image_height, image_width = image.shape
    filter_height, filter_width = filter.shape

    
    
    # Flatten to 1D buffers (required by the lab)
    image_1d = image.ravel()
    filter_1d = filter.ravel()
    out_1d = np.empty_like(image_1d)

    # Create context + queue (same style as vecAdd example)
    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)

    # Build kernel from file
    prg = cl.Program(ctx, open("convKernel.cl").read()).build()
    conv = prg.convolve_2d   # kernel name must match the .cl file

    # Create GPU buffers
    mf = cl.mem_flags
    image_g  = cl.Buffer(ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=image_1d)
    filter_g = cl.Buffer(ctx, mf.READ_ONLY  | mf.COPY_HOST_PTR, hostbuf=filter_1d)
    out_g    = cl.Buffer(ctx, mf.WRITE_ONLY, out_1d.nbytes)

    global_size = (image_width, image_height)

    conv(
        queue,
        global_size,
        None,
        image_g,
        filter_g,
        out_g,
        np.int32(image_width),
        np.int32(image_height),
        np.int32(filter_width),
        np.int32(filter_height),
    ).wait()

    cl.enqueue_copy(queue, out_1d, out_g).wait()
    return out_1d.reshape((image_height, image_width))


#----------------------------------------------------
# function to convolve image using opencl and local memory
def convolve2d_opencl_local(image, filter):
    pass


#----------------------------------------------------
# Main
if __name__ == "__main__":  

    image = read_image("ecs.jpg")  # Uncomment to read from file
    display_image(image)  # Uncomment to display the image

    # Define a sample filter (7x7)
    boxblur7 = np.array([[1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49],
                         [1/49, 1/49, 1/49, 1/49, 1/49, 1/49, 1/49]], dtype=np.float32)

    filter = boxblur7

    start_time = time()

    # Convolve the image either with pure python, global openCL, or local openCL
    convolved_image = convolve2d(image, filter)
    convolved_image = convolve2d_opencl(image, filter)
    #convolved_image = convolve2d_opencl_local(image, filter)
    
    end_time = time()

    display_image(convolved_image)
    print("Time taken for convolution:", end_time - start_time, "seconds")

