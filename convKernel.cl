__kernel void convolve_2d(
    __global const float *image,
    __global const float *filter,
    __global float *out,

    int width,
    int height,
    int filterHeight,
    int filterWidth
){
    //the x and y center value, the value we return at (x,y)
    int globalX  = get_global_id(0);
    int globalY = get_global_id(1);

    int padWidth = filterWidth/2;
    int padHeight = filterHeight/2;

    //do work inside the filter
    float sum;
    for (int fx = 0; fx<filterWidth;fx++){
        for (int fy = 0; fy<filterHeight; fy++){
            int posXInFilter = globalX + fx - padWidth;
            int posYInFilter = globalY + fy - padHeight;

            //bound check
            if (posXInFilter >= 0 && posXInFilter < width && posYInFilter >= 0 && posYInFilter < height) {
                //get value from filter and from original graph;
                float imgVal = image[posYInFilter * width + posXInFilter];
                float fVal   = filter[fy * filterWidth + fx];
                sum += imgVal * fVal;
            }
        }
    }

    out[globalY * width + globalX] = sum;


}




