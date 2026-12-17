# ----- Libraries -----
from PIL import Image
import os
import sys
import time
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from collections import deque
# ------ 


# ---- HELP ----


def show_help():
    print("""
IMAGE PROCESSOR - HELP
======================

Usage:
    python app.py --command -argument=value [...]

All image paths must point to valid image files.
For image processing operations, -input and -output are required.
For image quality metrics, -input and -compared are required.

--------------------------------------------------
BASIC IMAGE OPERATIONS
--------------------------------------------------

1. --brightness
   Modifies the brightness of an image by adding a constant
   value to every pixel.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.
       -value=INTEGER    Brightness adjustment.

   Values:
       Positive values make the image brighter.
       Negative values make the image darker.
       Zero leaves the image unchanged.
       Pixel values are clipped to [0, 255].

   Example:
       python app.py --brightness -input=images_input/lena.bmp -output=images_output/bright.bmp -value=30


2. --contrast
   Modifies image contrast using a linear transformation
   around the intensity value 127.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.
       -value=NUMBER     Contrast factor (alpha).

   Values:
       alpha > 1 increases contrast.
       0 < alpha < 1 decreases contrast.
       alpha = 1 preserves the original contrast.
       alpha = 0 produces a uniform mid-gray image.
       Negative values invert intensity differences around 127.

   Example:
       python app.py --contrast -input=images_input/lena.bmp -output=images_output/contrast.bmp -value=1.5


3. --negative
   Creates the negative of an image by subtracting each
   pixel value from 255.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.

   Example:
       python app.py --negative -input=images_input/lena.bmp -output=images_output/negative.bmp


--------------------------------------------------
GEOMETRIC TRANSFORMATIONS
--------------------------------------------------

4. --hflip
   Flips an image horizontally, reversing its columns.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.

   Example:
       python app.py --hflip -input=images_input/lena.bmp -output=images_output/hflip.bmp


5. --vflip
   Flips an image vertically, reversing its rows.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.

   Example:
       python app.py --vflip -input=images_input/lena.bmp -output=images_output/vflip.bmp


6. --dflip
   Reverses both rows and columns, producing a 180-degree rotation.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.

   Example:
       python app.py --dflip -input=images_input/lena.bmp -output=images_output/dflip.bmp


7. --shrink
   Reduces image dimensions by an integer factor, keeping one
   pixel from each factor-by-factor region (top-left pixel).

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.
       -value=INTEGER    Shrinking factor (greater than zero).

   Example:
       python app.py --shrink -input=images_input/lena.bmp -output=images_output/small.bmp -value=2


8. --enlarge
   Enlarges an image by an integer factor using nearest-neighbor
   replication. Each pixel is repeated horizontally and vertically.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the processed image.
       -value=INTEGER    Enlargement factor (greater than zero).

   Example:
       python app.py --enlarge -input=images_input/lena.bmp -output=images_output/large.bmp -value=2


--------------------------------------------------
NOISE REMOVAL FILTERS (N4)
--------------------------------------------------

9. --amean
   Applies an arithmetic mean filter. Each pixel is replaced
   by the arithmetic mean of the pixel values in its local window.
   This reduces local variations but may blur edges and details.

   Required parameters:
       -input=PATH       Path to the input image.
       -output=PATH      Path to save the filtered image.

   Optional parameters:
       -m=INTEGER        Window height (default: 3).
       -n=INTEGER        Window width (default: 3).

   Notes:
       The default window size is 3x3.
       Border pixels outside the processed region remain unchanged.

   Example:
       python app.py --amean -input=images_input/lena.bmp -output=images_output/amean.bmp -m=3 -n=3


10. --mid
    Applies a midpoint filter. Each pixel is replaced by the
    average of the minimum and maximum values in its local window.

    Required parameters:
        -input=PATH       Path to the input image.
        -output=PATH      Path to save the filtered image.

    Optional parameters:
        -m=INTEGER        Window height (default: 3).
        -n=INTEGER        Window width (default: 3).

    Notes:
        The default window size is 3x3.
        Border pixels outside the processed region remain unchanged.

    Example:
        python app.py --mid -input=images_input/lena.bmp -output=images_output/mid.bmp -m=3 -n=3


--------------------------------------------------
IMAGE QUALITY METRICS
--------------------------------------------------

All metrics compare the input image with a second image.
Use the original noise-free image as -input when evaluating
noise removal results, and the noisy or filtered image as -compared.

11. --mse
    Calculates the Mean Squared Error between two images.

    Required parameters:
        -input=PATH       Path to the original image.
        -compared=PATH    Path to the image being evaluated.


    Example:
        python app.py --mse -input=images_input/lena.bmp -compared=images_output/amean.bmp


12. --pmse
    Calculates the Peak-normalized Mean Squared Error by dividing
    the MSE by the square of the maximum intensity in the input image.

    Required parameters:
        -input=PATH       Path to the original image.
        -compared=PATH    Path to the image being evaluated.

    Example:
        python app.py --pmse -input=images_input/lena.bmp -compared=images_output/amean.bmp


13. --snr
    Calculates the Signal-to-Noise Ratio in decibels (dB).

    Required parameters:
        -input=PATH       Path to the original image.
        -compared=PATH    Path to the image being evaluated.


    Example:
        python app.py --snr -input=images_input/lena.bmp -compared=images_output/amean.bmp


14. --psnr
    Calculates the Peak Signal-to-Noise Ratio in decibels (dB).

    Required parameters:
        -input=PATH       Path to the original image.
        -compared=PATH    Path to the image being evaluated.

    Example:
        python app.py --psnr -input=images_input/lena.bmp -compared=images_output/amean.bmp


15. --md
    Calculates the Maximum Difference between two images,
    defined as the largest absolute pixel-value difference.

    Required parameters:
        -input=PATH       Path to the original image.
        -compared=PATH    Path to the image being evaluated.

    Example:
        python app.py --md -input=images_input/lena.bmp -compared=images_output/amean.bmp


--------------------------------------------------
HISTOGRAMS (H1)
--------------------------------------------------

1. --histogram
   Computes the normalized histogram of an image (256 bins,
   each value divided by the total number of pixels).
   Optionally saves it as a bar chart.

   Required parameters:
       -input=PATH       Path to the input image.

   Optional parameters:
       -channel=INTEGER  Color channel to analyze (default: 0).
                         Ignored for grayscale images.
       -image=1          If present, saves the histogram as a plot.
       -output=PATH      Path to save the plot
                         (default: images_output/histogram.png).

   Notes:
       -output is only used when -image is given.

   Example:
       python app.py --histogram -input=images_input/lena.bmp -image=1 -output=images_output/hist.png


2. --huniform
   Enhances an image using the uniform histogram modification
   (histogram equalization), remapping brightness levels so that
   they spread between a minimum and a maximum value.

   Required parameters:
       -input=PATH       Path to the input image.

   Optional parameters:
       -minimum=INTEGER  Minimum output brightness (default: 0).
       -maximum=INTEGER  Maximum output brightness (default: 255).
       -channel=INTEGER  Color channel to transform (default: 0).
                         Ignored for grayscale images.
       -output=PATH      Path to save the processed image
                         (default: images_output/enhanced_uniform.png).

   Values:
       0 <= minimum < maximum <= 255, otherwise an error is raised.

   Notes:
       In color images, only the selected channel is modified.

   Example:
       python app.py --huniform -input=images_input/lena.bmp -output=images_output/huniform.bmp -minimum=0 -maximum=255


--------------------------------------------------
IMAGE CHARACTERISTICS (C1 - C6)
--------------------------------------------------

All characteristics are computed from the normalized histogram
and printed on screen. No output image is produced.

   Required parameters (for all of them):
       -input=PATH       Path to the input image.

   Optional parameters (for all of them):
       -channel=INTEGER  Color channel to analyze (default: 0).
                         Ignored for grayscale images.

3. --cmean
   Calculates the mean brightness of the image.

   Example:
       python app.py --cmean -input=images_input/lena.bmp


4. --cvariance
   Calculates the variance of the brightness levels.

   Example:
       python app.py --cvariance -input=images_input/lena.bmp


5. --cstdev
   Calculates the standard deviation (square root of the variance).

   Example:
       python app.py --cstdev -input=images_input/lena.bmp


6. --cvarcoi
   Calculates the variation coefficient I (standard deviation
   divided by the mean).

   Notes:
       Returns NaN if the mean is zero.

   Example:
       python app.py --cvarcoi -input=images_input/lena.bmp


7. --casyco
   Calculates the asymmetry coefficient (skewness) of the histogram.

   Notes:
       Returns NaN if the standard deviation is zero.

   Example:
       python app.py --casyco -input=images_input/lena.bmp


8. --cflaco
   Calculates the flattening coefficient (excess kurtosis)
   of the histogram.

   Notes:
       Returns NaN if the standard deviation is zero.

   Example:
       python app.py --cflaco -input=images_input/lena.bmp


9. --cvarcoii
   Calculates the variation coefficient II (sum of the squared
   histogram values).

   Example:
       python app.py --cvarcoii -input=images_input/lena.bmp


10. --centropy
    Calculates the information source entropy of the image,
    in bits.

    Example:
        python app.py --centropy -input=images_input/lena.bmp


--------------------------------------------------
LINEAR FILTERING - CONVOLUTION (S4)
--------------------------------------------------

11. --convolution
    Applies a 3x3 convolution mask to the image (universal
    implementation, slow). The masks are directional edge
    detectors.

    Required parameters:
        -input=PATH       Path to the input image.

    Optional parameters:
        -mask=NAME        Mask to apply: S, SW, W or NW (default: S).
        -output=PATH      Path to save the processed image.
        
    Example:
        python app.py --convolution -input=images_input/lena.bmp -output=images_output/conv.bmp -mask=SW

12. --sexdetii
    Optimized version of the convolution with mask S. It uses
    row sums and vectorized operations, producing the same
    result as --convolution much faster.

    Required parameters:
        -input=PATH       Path to the input image.

    Optional parameters:
        -output=PATH      Path to save the processed image.

    Example:
        python app.py --sexdetii -input=images_input/lena.bmp -output=images_output/sexdetii.bmp

--------------------------------------------------
NON-LINEAR FILTERING - SOBEL OPERATOR (O3)
--------------------------------------------------

13. --osobel
    Applies the Sobel operator for edge detection. For each pixel,
    the horizontal and vertical gradients are computed and combined
    as sqrt(X^2 + Y^2).

    Required parameters:
        -input=PATH       Path to the input image.

    Optional parameters:
        -output=PATH      Path to save the processed image.

    Example:
        python app.py --osobel -input=images_input/lena.bmp -output=images_output/sobel.bmp


--------------------------------------------------
EXECUTION TIME
--------------------------------------------------

14. --benchmark
    Compares the execution time of --convolution (mask S) and
    --sexdetii on one or several images, and prints a table
    with the times and the speedup.

    Required parameters:
        -input=PATH[,PATH,...]  One or more image paths,
                                separated by commas (no spaces).

    Example:
        python app.py --benchmark -input=images_input/lena.bmp,images_input/boat.bmp

--------------------------------------------------
MORPHOLOGICAL OPERATIONS (M7)
--------------------------------------------------

The image is thresholded to 1 bit (object = pixel > threshold).

   Required parameters (for all of them):
       -input=PATH       Path to the input image.

   Optional parameters (for all of them):
       -se=NAME          Structural element: cross, square (default: cross).
                         For --hmt: isolated, endpoint, corner
                         (default: isolated).
       -threshold=INTEGER  Binarization threshold (default: 127).
       -channel=INTEGER  Color channel to use (default: 0).
                         Ignored for grayscale images.
       -invert=1         Swaps object and background.
       -image=1          If present, saves the result as an image.
       -output=PATH      Path to save the result (only used with -image=1;
                         default: images_output/<operation>.bmp).

   All of them return the resulting boolean array. Without -image=1
   nothing is saved or printed, so use it to see the result.
   (--skeleton is the exception, see below.)

15. --dilation   16. --erosion   17. --opening   18. --closing
    Basic operations: A (+) B, A (-) B, (A (-) B) (+) B, (A (+) B) (-) B.

    Example:
        python app2.py --closing -input=images_input/shapes.bmp -se=square -image=1


19. --hmt
    Hit-or-miss transform: (A (-) B1) AND (A^c (-) B2).
    Available elements:
        isolated   Isolated pixel (object pixel with all 8 neighbours
                   in the background).
        endpoint   End point of a line going to the east.
        corner     Top-left convex corner.

    Example:
        python app2.py --hmt -input=images_input/shapes.bmp -se=isolated -image=1


20. --skeleton
    Morphological skeleton S(A) = union of S_k(A). It always saves the
    image (default images_output/skeleton.bmp) and does not need
    -image=1. It also prints the structural element, the threshold,
    the number of erosion iterations and the number of skeleton pixels.
    Accepts -se=cross|square (default: cross), -threshold, -channel,
    -invert and -output.

    Example:
        python app2.py --skeleton -input=images_input/shapes.bmp -se=square


--------------------------------------------------
REGION GROWING (R1)
--------------------------------------------------

21. --region
    Segments an image with region growing from the given seeds.
    Each seed creates a region, and neighbours are added if they
    fulfil the homogeneity criterion. Optionally, touching regions
    with similar means are merged at the end.

    Required parameters:
        -input=PATH         Path to the input image.

    Optional parameters:
        -seeds=r:c,r:c      Seeds as row:column, separated by commas.
                            If absent (or -seeds=pick), the image is shown
                            and the seeds are chosen by clicking on it.

    Optional parameters:
        -criterion=NAME     mean, seed or neighbor (default: mean).
                            mean     : pixel close to the current region mean.
                            seed     : pixel close to the seed value.
                            neighbor : pixel close to the neighbour that
                                       reached it.
        -T=NUMBER           Similarity threshold (default: 15).
        -conn=4|8           Connectivity (default: 8).
        -merge=NUMBER       Threshold for the final merging
                            (if absent, no merging).
        -channel=INTEGER    Color channel to use (default: 0).
                            Ignored for grayscale images.
        -output=PATH        Path to save the result
                            (default: images_output/region.bmp).

    Notes:
        The output image has one grey level per region; pixels that
        do not belong to any region are black. The number of regions
        and the execution time are printed on screen.
        A seed that falls inside a region already created by a
        previous seed is skipped.

    Example:
        python app2.py --region -input=images_input/lena.bmp -seeds=100:60,200:150 -criterion=seed -T=20 -merge=15


--------------------------------------------------
BINARIZATION (diagnostic)
--------------------------------------------------

22. --binarize
    Thresholds the image to 1 bit (object = pixel > threshold) with
    the same procedure used by the morphological operations, and
    saves the binary image. It prints the shape and dtype of the
    image read, its first unique values, and the percentage of
    object pixels. Useful to choose a good -threshold before using
    the morphological operations.

    Required parameters:
        -input=PATH         Path to the input image.

    Optional parameters:
        -threshold=INTEGER  Binarization threshold (default: 127).
        -channel=INTEGER    Color channel to use (default: 0).
                            Ignored for grayscale images.
        -invert=1           Swaps object and background.
        -output=PATH        Path to save the result (it is always saved;
                            default: images_output/binarized.bmp).

    Example:
        python app2.py --binarize -input=images_input/shapes.bmp -threshold=100 -invert=1

"""
)



# ----- Code ------


# Basic Functions


def readimage(path):
    im = Image.open(path)
    
    
    arr = np.array(im.getdata())
    
    if arr.ndim == 1: 
        numColorChannels = 1
        arr = arr.reshape(im.size[1], im.size[0])
  
    else:
        numColorChannels = arr.shape[1]
        arr = arr.reshape(im.size[1], im.size[0], numColorChannels)

    return arr


def saveimage(arr, output=None):

    newIm = Image.fromarray(arr.astype(np.uint8))

    if output:
        newIm.save(output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"images_output/result-{timestamp}.bmp"
        newIm.save(default_name)


def parse_params(params):
    dic_param = dict()
    for param in params:
        values = param.strip('-').split('=')
        dic_param[values[0]] = values[1]
    return dic_param


# ------- Elementary operations ----------


#(B1) Image brightness modification (--brightness)

def doBrightness(params):
    dic_param = parse_params(params)

    imag = readimage(dic_param['input'])

    constant = int(dic_param['value'])

    if constant <= 0:
        imag = np.maximum(0, imag + constant)

    else:
        imag = np.minimum(255, imag + constant)

    saveimage(imag, dic_param.get('output'))


# (B2) Image contrast modification (--contrast)
def doContrast(params):
    # lineal version
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    alpha = float(dic_param['value'])
    center = 127
    result = np.minimum(255, np.maximum(0, center + alpha * (imag - center)))
    result = result.astype(np.uint8)
    saveimage(result, dic_param.get('output'))


# (B3) Negative (--negative)
def doNegative(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    result = 255 - imag
    saveimage(result, dic_param.get('output'))
    


# ------- Geometric transforms ----------
   
# (G1) Horizontal flip (--hflip)    
def doHorFlip(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    result = imag[:, ::-1]
    saveimage(result, dic_param.get('output'))
    


# (G2) Vertical flip (--vflip)
def doVerFlip(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    result = imag[::-1]
    saveimage(result, dic_param.get('output'))



# (G3) Diagonal flip (--dflip)
def doDiagonalFlip(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    result = imag[::-1, ::-1]
    saveimage(result, dic_param.get('output'))
 


# (G4) Image shrinking (--shrink)
def doShrink(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    factor = int(dic_param['value'])
    zeros = imag[::factor, ::factor]
    saveimage(zeros, dic_param.get('output'))
       
    

# (G5) Image enlargement (--enlarge)
def doEnlargement(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])
    factor = int(dic_param['value'])
    zeros = np.repeat(np.repeat(imag, factor, axis=0), factor, axis=1)
    saveimage(zeros, dic_param.get('output'))


# ----- noise removal methods-----

def doAMF(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])

    m = int(dic_param.get('m', 3))
    n = int(dic_param.get('n', 3))
    imag_new = np.copy(imag)
    height = imag.shape[0]
    width = imag.shape[1]
   
    offset_m = m // 2
    offset_n = n // 2
    
    for x in range(offset_m, height - offset_m):
        for y in range(offset_n, width - offset_n):
            if imag.ndim == 3:
                window = imag[x - offset_m : x + offset_m + 1, y - offset_n : y + offset_n + 1, :]
                imag_new[x, y] =  np.mean(window,axis=(0,1))
            else:
                window = imag[x - offset_m : x + offset_m + 1, y - offset_n : y + offset_n + 1]
                imag_new[x, y] =  np.mean(window)
    imag_new = imag_new.astype(np.uint8)
    saveimage(imag_new, dic_param.get('output'))




def doMidpoint(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input'])

    m = int(dic_param.get('m', 3))
    n = int(dic_param.get('n', 3))
    imag_new = np.copy(imag)
    height = imag.shape[0]
    width = imag.shape[1]

    offset_m = m // 2
    offset_n = n // 2
    
    for x in range(offset_m, height - offset_m):
        for y in range(offset_n, width - offset_n):
            if imag.ndim == 3:
                window = imag[x - offset_m : x + offset_m + 1, y - offset_n : y + offset_n + 1, :]
                vmin = np.min(window, axis=(0, 1))
                vmax = np.max(window, axis=(0, 1))      
            else:
                window = imag[x - offset_m : x + offset_m + 1, y - offset_n : y + offset_n + 1]
                vmin = np.min(window)
                vmax = np.max(window)  
            imag_new[x, y] = (vmax.astype(np.float32) + vmin.astype(np.float32)) / 2            
    imag_new = imag_new.astype(np.uint8)
    saveimage(imag_new, dic_param.get('output'))
    

# ------- Geometric transforms ----------

# (E1) Mean square error (--mse)
def doMSE(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    img_res = readimage(dic_param['compared'])
    
    img1_f = img.astype(np.float32)
    img2_f = img_res.astype(np.float32)
    mse_value = np.mean((img1_f - img2_f) ** 2)
    print(f"MSE is: {mse_value:.4f}")
    
def doPMSE(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    img_res = readimage(dic_param['compared'])
    img1_f = img.astype(np.float32)
    img2_f = img_res.astype(np.float32)
    mse_value = np.mean((img1_f - img2_f) ** 2)
    if mse_value == 0:
        pmse_value = 0.0
    else:
        pmse_value = mse_value / (np.max(img1_f) ** 2)
    print(f"PMSE is: {pmse_value:.4f}")
        
        
def doMD(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    img_res = readimage(dic_param['compared'])

    img1_f = img.astype(np.float32)
    img2_f = img_res.astype(np.float32)

    md_value = np.max(np.abs(img1_f - img2_f))

    print(f"MD is: {md_value:.4f}")        
    
        

# Signal-to-noise ratio (--snr)
def doSNR(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    img_res = readimage(dic_param['compared'])

    img1_f = img.astype(np.float32)
    img2_f = img_res.astype(np.float32)

    signal_power = np.sum(img1_f ** 2)
    noise_power = np.sum((img1_f - img2_f) ** 2)

    if noise_power == 0:
        snr_value = float('inf')
    elif signal_power == 0:
        snr_value = float('-inf')
    else:
        snr_value = 10 * np.log10(signal_power / noise_power)

    print(f"SNR is: {snr_value:.4f} dB")


# Peak signal-to-noise ratio (--psnr)
def doPSNR(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    img_res = readimage(dic_param['compared'])

    img1_f = img.astype(np.float32)
    img2_f = img_res.astype(np.float32)

    noise_power = np.sum((img1_f - img2_f) ** 2)
    peak_value = np.max(img1_f)

    if noise_power == 0:
        psnr_value = float('inf')
    elif peak_value == 0:
        psnr_value = float('-inf')
    else:
        psnr_value = 10 * np.log10(
            (img1_f.size * peak_value ** 2) / noise_power
        )

    print(f"PSNR is: {psnr_value:.4f} dB")
    
    
L = 256


# ------- BUILDING AND SAVING HISTOGRAMS -----------
def doHistogram(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])

    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img = img[:, :, channel]

    histogram, bins = np.histogram(img, bins=256, range=(0, 256)) 
    histogram = histogram / (img.shape[0] * img.shape[1])

    if dic_param.get('image', False):
        plt.bar(range(256), histogram, width=1)
        plt.savefig(dic_param.get('output', 'images_output/histogram.png'))
        plt.close()

    return histogram




# -------- HISTOGRAM CALCULATION ALGORITHM --------- 
# H1



def doHUniform(params):
    histogram = doHistogram(params)
   
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])

    s = np.zeros_like(histogram)


    minimum = int(dic_param.get('minimum', 0))
    maximum = int(dic_param.get('maximum', L-1)) #L-1=255


    if not (0 <= minimum < maximum < L):
        raise ValueError("Invalid minimum or maximum values")


    for i in range(len(s)):
        s[i] = (maximum-minimum)*np.sum(histogram[0:i+1]) + minimum

    s = np.round(s).astype(np.uint8)


    img_enhanced = np.copy(img)

    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img_enhanced[:, :, channel] = s[img[:, :, channel]]

    else:
        img_enhanced = s[img]


    output_path = dic_param.get('output', 'images_output/enhanced_uniform.png')
    saveimage(img_enhanced, output_path)

    return img_enhanced



# ---------- IMAGE CHARACTERISTICS ----------------
# C1
def cmean(params):
    p = doHistogram(params)
    m = np.arange(L)
    mean = np.sum(m * p)
    print(f"Mean: {mean}")
    return mean

def cvariance(params):
    p = doHistogram(params)
    m = np.arange(L)
    mean = np.sum(m * p)
    variance = np.sum((m-mean)**2*p)
    print(f"Variance: {variance}")
    return variance
    

# C2

def cstdev(params):
    p = doHistogram(params)
    m = np.arange(L)
    mean = np.sum(m * p)
    variance = np.sum((m-mean)**2*p)
    sigma = np.sqrt(variance)
    print(f'Standard deviation: {sigma}')
    return sigma


def cvarcoi(params):
    p = doHistogram(params)
    m = np.arange(L)
    mean = np.sum(m * p)
    variance = np.sum((m-mean)**2*p)
    sigma = np.sqrt(variance)
    if mean !=0:
        result = sigma/mean
    else:
        result = float('nan')
    print(f"Variation coefficient I: {result}")
    return result


# C3
def casyco(params):

    p = doHistogram(params)
    m = np.arange(L)

    mean = np.sum(m * p)
    variance = np.sum((m - mean) ** 2 * p)
    sigma = np.sqrt(variance)
    if sigma ** 3 > 0:
        result = np.sum((m - mean) ** 3 * p) / sigma ** 3
    else:
        result = float('nan')

    print(f"Asymmetry coefficient: {result}")
    return result

# C4
def cflaco(params):
    p = doHistogram(params)
    m = np.arange(L)

    mean = np.sum(m * p)
    variance = np.sum((m - mean) ** 2 * p)
    sigma = np.sqrt(variance)
    if sigma >0:
        result = np.sum((m - mean) ** 4 * p) / sigma ** 4 - 3
    else:
        result = float('nan')    
    print(f"Flattening coefficient: {result}")
    return result


# C5
def cvarcoii(params):
    p = doHistogram(params)
    result = np.sum(p ** 2)
    print(f"Variation coefficient II: {result}")
    return result


#C6
def centropy(params):
    p = doHistogram(params)
    p = p[p > 0]
    result = -np.sum(p * np.log2(p))
    print(f"Entropy: {result}")
    return result




# ------ Implementation of linear image filtration algorithm in spatial domain basing on convolution --------
# S4


S4_MASKS = {
    'S':  np.array([[-1, -1, -1],
                    [ 1, -2,  1],
                    [ 1,  1,  1]]),
    'SW': np.array([[ 1, -1, -1],
                    [ 1, -2, -1],
                    [ 1,  1,  1]]),
    'W':  np.array([[ 1,  1, -1],
                    [ 1, -2, -1],
                    [ 1,  1, -1]]),
    'NW': np.array([[ 1,  1,  1],
                    [ 1, -2, -1],
                    [ 1, -1, -1]]),
}


# UNIVERSAL CONVOLUTION

def doConvolution(params):
    dic_param = parse_params(params)
    x = readimage(dic_param['input'])
    h = S4_MASKS[dic_param.get('mask', 'S')]

    M = h.shape[0] // 2
    P, Q = x.shape[0], x.shape[1]
    g = x.astype(float)

    for p in range(M, P - M):
        for q in range(M, Q - M):
            total = 0
            for i in range(-M, M + 1):
                for j in range(-M, M + 1):
                    total += h[M - i, M - j] * x[p + i, q + j]
            g[p, q] = total
    result = np.clip(np.round(g), 0, L - 1).astype(np.uint8)
    saveimage(result, dic_param.get('output'))
    return result



# OPTIMIZED CONVOLUTION

def doSExDetII(params):
    dic_param = parse_params(params)
    x = readimage(dic_param['input']).astype(np.int32)  

    P, Q = x.shape[0], x.shape[1]
    g = x.copy()                                          
    rs = x[:, 0:Q-2] + x[:, 1:Q-1] + x[:, 2:Q]
    g[1:P-1, 1:Q-1] = rs[0:P-2] - rs[2:P] + rs[1:P-1] - 3 * x[1:P-1, 1:Q-1]

    result = np.clip(g, 0, L - 1).astype(np.uint8)
    saveimage(result, dic_param.get('output'))
    return result



# -------- Implement non-linear image filtration algorithm in the spatial domain -------------
# O3



def doSobel(params):
    dic_param = parse_params(params)
    imag = readimage(dic_param['input']).astype(np.int32)
    imag_new = imag.astype(np.float32) 

    height = imag.shape[0]
    width = imag.shape[1]

    # Offset para ignorar los bordes
    offset = 1

    for x in range(offset, height - offset):
        for y in range(offset, width - offset):

            
            A0 = imag[x-1, y-1]
            A1 = imag[x-1, y]
            A2 = imag[x-1, y+1]
            A3 = imag[x, y+1]
            A4 = imag[x+1, y+1]
            A5 = imag[x+1, y]
            A6 = imag[x+1, y-1]
            A7 = imag[x, y-1]

            
            X = (A2 + 2*A3 + A4) - (A0 + 2*A7 + A6)
            Y = (A0 + 2*A1 + A2) - (A6 + 2*A5 + A4)

            
            imag_new[x, y] = np.sqrt(X.astype(np.float32)**2 + Y.astype(np.float32)**2)

  
    imag_new = np.clip(imag_new, 0, 255).astype(np.uint8)

    saveimage(imag_new, dic_param.get('output'))
    return imag_new


# --- Time ---
def doBenchmark(params):
    dic_param = parse_params(params)
    print("| Image (size) | doConvolution [s] | doSExDetII [s] | Speedup |")
    print("|---|---|---|---|")
    for path in dic_param['input'].split(','):
        h, w = readimage(path).shape[:2]

        t0 = time.perf_counter()
        doConvolution([f'--input={path}', '--mask=S', '--output=images_output/bench1.bmp'])
        t_conv = time.perf_counter() - t0

        t0 = time.perf_counter()
        doSExDetII([f'--input={path}', '--output=images_output/bench2.bmp'])
        t_opt = time.perf_counter() - t0

        print(f"| {os.path.basename(path)} ({w}x{h}) | {t_conv:.3f} | {t_opt:.3f} | {t_conv / t_opt:.1f}x |")


# -------- MORPHOLOGICAL OPERATIONS (M7) --------

STRUCTURAL_ELEMENTS = {
    'cross': np.array([[0, 1, 0],
                       [1, 1, 1],
                       [0, 1, 0]], dtype=bool),

    'square': np.array([[1, 1, 1],
                        [1, 1, 1],
                        [1, 1, 1]], dtype=bool)
}


# funcion que convierte a blanco y negro
def to_binary(img, threshold=127, channel=0, invert=False):
    if img.ndim == 3:
        # si tiene 3 dimensiones se queda con un solo canal, por defecto R
        img = img[:, :, channel]

    # compara cada pixel con threshold : si los pixeles con valor
    # mayor al umbral son True, los menores son False.
    binary = img > threshold

    if invert: #si el parametro invert esta activado
        binary = ~binary
         # aplica la negacion logica bit a bit sobre el arreglo booleano binary
         # convierte los true en false y viceversa

    return binary


def dilation(A, B):
    # Engorda o agranda las zonas blancas (True) de una imagen binaria
    # 𝐴⊕𝐵 = {𝑝∈ℤ2:𝑝=𝑎+𝑏,𝑎∈𝐴,𝑏∈𝐵} --> expande las regiones activas (True/blanco)de A según la forma de B.
    # A = la imagen binaria de entrada
    # B = la máscara o elemento estructural
    height, width = A.shape
    result = np.zeros_like(A, dtype=bool)
    # crea un arreglo con las mismas dim. que A, lleno de Falses y de tipo bool


    center_y, center_x = B.shape[0] // 2, B.shape[1] // 2
    # Calcula las coordenadas del centro del elemento estructurante B

    for i, j in np.argwhere(B):
        # .argwhere(B) devuelve las coordenadas (i, j) de todos 
        # los elementos verdaderos (True o distintos de cero) dentro de B.
        # El bucle recorre cada uno de esos puntos activos
                
        dy, dx = i - center_y, j - center_x
        # calcula el desplazamiento. Si (i, j) coincide con el centro, dy = 0 y dx = 0



        # para evitar salirnos cuando se aplica el desplazamiento
        # - src_y0, src_y1: rango de filas válido en A
        # - src_x0, src_x1: rango de columnas válido en A
        src_y0 = max(0, -dy)
        src_y1 = min(height, height - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(width, width - dx)


        #Calcula los límites correspondientes en la imagen destino result
        # sumando el desplazamiento (dy, dx) a los rangos de origen.
        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx

        # Copia el bloque desplazado de A sobre result usando la operación 
        # OR lógico acumulativo (|=). Así, si un píxel de result ya era True 
        # por un desplazamiento anterior, se mantiene en True.
        result[dst_y0:dst_y1, dst_x0:dst_x1] |= \
            A[src_y0:src_y1, src_x0:src_x1]

    return result


def erosion(A, B):
    # filtro que encoge las zonas blancas de una imagen en blanco y negro

    height, width = A.shape
    result = np.ones_like(A, dtype=bool)
    # Empieza con result lleno de True

    # Calcula el centro de B
    center_y, center_x = B.shape[0] // 2, B.shape[1] // 2

    for i, j in np.argwhere(B):
        # Recorre las coordenadas (i, j) de cada True dentro de B
        
        # Calcula el desplazamiento relativo de ese punto de B respecto al centro
        dy, dx = i - center_y, j - center_x

        # Crea una matriz temporal shifted llena de False para guardar A desplazada en este paso concreto
        shifted = np.zeros_like(A, dtype=bool)

    
        # Calcula el trozo válido de A (src) que se va a copiar. Nota el signo 
        # respecto a la dilatación: aquí suma dy y dx en los límites de origen 
        # porque está desplazando en sentido opuesto para alinear el centro de B 
        # con cada posición de A
        src_y0 = max(0, dy)
        src_y1 = min(height, height + dy)
        src_x0 = max(0, dx)
        src_x1 = min(width, width + dx)
       
        # Calcula dónde cae ese bloque copiado dentro de shifted (dst), restando dy y dx
        dst_y0 = src_y0 - dy
        dst_y1 = src_y1 - dy
        dst_x0 = src_x0 - dx
        dst_x1 = src_x1 - dx

        # Coloca el bloque desplazado de A dentro de shifted. Los bordes que no reciben datos se quedan en False
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = \
            A[src_y0:src_y1, src_x0:src_x1]

        # Aplica un AND lógico acumulativo (&=): un píxel de result sigue siendo True solo si ya era True antes Y también es True en shifted
        result &= shifted

    return result


def opening(A, B):
    # primero hace erosion: encoge todo lo blanco. Si había puntos
    # sueltos pequeños (1s aislados) desaparecen del todo. El objeto 
    # también se hace más pequeño.
        
    # luego se hace dilatación. El objeto principal recupera su tamaño
    # aproximado de antes.
        
    # Sirve para limpiar motas o ruido blanco suelto del fondo dejando
    # el objeto grando mas o menos como estaba.
    return dilation(erosion(A, B), B)


def closing(A, B):
    # primero infla todo lo blanco -> Si dentro de la zona blanca habia un 
    # agujerito negro pequeño, se tapa. Si dos trozos blancos estaban casi 
    # pegados, se unen.
    
    # luego encoge lo que quedó. El borde exterior del objeto vuelve a un tamaño
    # parecido al original.
    return erosion(dilation(A, B), B)


def hit_or_miss(A, B1, B2):
    # Recibe la imagen binaria A y dos plantillas:
    # - B1: qué posiciones deben ser blancas
    # - B2: qué posiciones deben ser negras
    # HMT(A) = (A erosion B1) AND (A^c erosion B2); B1 (hit) and B2 (miss) must be disjoint
    if np.any(B1 & B2):
        # Comprueba que B1 y B2 no pidan cosas contradictorias en la misma casilla. Una posición no puede ser a la vez 1 en A y 0 en A;
        raise ValueError("HMT: B1 (hit) and B2 (miss) must be disjoint")
    return erosion(A, B1) & erosion(~A, B2)
    # erosion(A, B1) marca con 1 los lugares donde encaja el patrón blanco B1 dentro de A
    # erosion(~A, B2) invierte A (~A, donde los 0 pasan a 1 y los 1 a 0) y marca con 1 los lugares donde encaja el patrón negro B2
    # Con & (AND), solo queda 1 en los píxeles que cumplen ambas condiciones a la vez


# Esto es un diccionario con tres moldes listos para usar en hit_or_miss: cada clave ('isolated', 'endpoint', 'corner') guarda una pareja (B1, B2)
# La regla de lectura es:
# - B1 (1) = aquí tiene que haber 1 (objeto / blanco).
# - B2 (1) = aquí tiene que haber 0 (fondo / negro).
# - 0 en ambos = da igual lo que haya ahí (no se exige nada).


HMT_ELEMENTS = {
    # isolated pixel: only the centre is object, the 8 neighbours are background
    'isolated': (np.array([[0, 0, 0],
                           [0, 1, 0],
                           [0, 0, 0]], dtype=bool),
                 np.array([[1, 1, 1],
                           [1, 0, 1],
                           [1, 1, 1]], dtype=bool)),
    # end point of a line going to the east
    'endpoint': (np.array([[0, 0, 0],
                           [0, 1, 1],
                           [0, 0, 0]], dtype=bool),
                 np.array([[1, 1, 0],
                           [1, 0, 0],
                           [1, 1, 0]], dtype=bool)),
    # top-left convex corner
    'corner': (np.array([[0, 0, 0],
                         [0, 1, 1],
                         [0, 1, 0]], dtype=bool),
               np.array([[1, 1, 0],
                         [1, 0, 0],
                         [0, 0, 0]], dtype=bool)),
}


# ---- Shared helpers for the morphological commands ----

def load_binary_input(dic_param):
    img = readimage(dic_param['input'])
    channel = int(dic_param.get('channel', 0))
    invert = dic_param.get('invert', '0') == '1'
    threshold = int(dic_param.get('threshold', 127))
    return to_binary(img, threshold, channel, invert)


def get_structural_element(dic_param, key='se', default='cross'):
    # busca y devuelve el elemento estructurante (B) elegido en la configuración 
    # (dic_param) dentro de un diccionario predefinido llamado STRUCTURAL_ELEMENTS

    name = dic_param.get(key, default).lower()
    if name not in STRUCTURAL_ELEMENTS:
        raise ValueError(
            f"Unknown structural element: {name}. "
            f"Available: {list(STRUCTURAL_ELEMENTS.keys())}"
        )
    return name, STRUCTURAL_ELEMENTS[name]


def save_binary(result, dic_param, default_output, force=False):
    # saves only if -image=1 (or force=True)
    if dic_param.get('image', '0') == '1':
        saveimage(result.astype(np.uint8) * 255,
                  dic_param.get('output', default_output))


def doDilation(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    _, B = get_structural_element(dic_param)

    result = dilation(A, B)

    save_binary(result, dic_param, 'images_output/dilation.bmp')
    return result


def doErosion(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    _, B = get_structural_element(dic_param)

    result = erosion(A, B)

    save_binary(result, dic_param, 'images_output/erosion.bmp')
    return result


def doOpening(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    _, B = get_structural_element(dic_param)

    result = opening(A, B)

    save_binary(result, dic_param, 'images_output/opening.bmp')
    return result


def doClosing(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    _, B = get_structural_element(dic_param)

    result = closing(A, B)

    save_binary(result, dic_param, 'images_output/closing.bmp')
    return result


def doHMT(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)

    name = dic_param.get('se', 'isolated').lower()
    if name not in HMT_ELEMENTS:
        raise ValueError(
            f"Unknown HMT structural element: {name}. "
            f"Available: {list(HMT_ELEMENTS.keys())}"
        )
    B1, B2 = HMT_ELEMENTS[name]

    result = hit_or_miss(A, B1, B2)

    save_binary(result, dic_param, 'images_output/hmt.bmp')
    return result


def morphological_skeleton(A, B):
    skeleton = np.zeros_like(A, dtype=bool)
    current = A.copy()
    # copia de A que irá encogiéndose en cada vuelta del bucle

    iterations = 0

    while np.any(current):
        # Repite el bucle mientras quede al menos un 1 (True) en current

        eroded = erosion(current, B)            # computed only once. encoge current una vez con B
        opened = dilation(eroded, B)            # dilata eroded con B.
        skeleton |= current & ~opened           # S_k = current \ opening(current)
         # current & ~opened -> Está en current (1) Y NO está en opened (0). Es decir: lo que perdiste en esta vuelta
        # skeleton |= .. -> Añade esos píxeles a skeleton sin borrar lo que ya tenías guardado de vueltas anteriores
        current = eroded                        # next level: one more erosion
        iterations += 1


    return skeleton, iterations


def doSkeleton(params):
    dic_param = parse_params(params)

    A = load_binary_input(dic_param)
    _, B = get_structural_element(dic_param)

    skeleton, iter = morphological_skeleton(A, B)
    # Ejecuta la función que vimos antes y recoge tanto la matriz skeleton como el número de vueltas (iterations


    result = skeleton.astype(np.uint8) * 255
    #Pasa los booleanos a 0 y 255 (blanco/negro)
    
    # y guarda el archivo en output_path
    output_path = dic_param.get('output', 'images_output/skeleton.bmp')
    saveimage(result, output_path)

    return skeleton


# ------ task 3 - R1 ------
# Works with grey images (1 channel) and colour images (3 channels).
# A pixel is a vector, and "similar" means that the distance between
# two pixels is <= T (for grey images it is just the difference of grey levels).


def is_similar(criterion, T, v, parent, seedval, mean):
    if criterion == 'mean':          # close to the region mean
        return abs(v - mean) <= T
    elif criterion == 'seed':        # close to the seed
        return abs(v - seedval) <= T
    elif criterion == 'neighbor':    # close to the pixel that reached it
        return abs(v - parent) <= T


def region_growing(img, seeds, criterion, T, connectivity=8):
    """
    It receives:
    - img        : grey image
    - seeds      : start point
    - criterion  : bool function that decides if the neighbor is similar enough
    - conectivity: how many neighbours we look (window)
    """
    h, w = img.shape
    labels = np.zeros((h, w), dtype=np.int32) # a table of the same size as the image
											  # a 0 means the pixel is not yet assigned to a region
											  # A 1 means the pixel belongs to region 1
											  # A 2 means the pixel belongs to region 2

    if connectivity == 8:
        # Up, down, left, right, and 4 diagonals
        neigh = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    else:
        # Up, down, left, right
        neigh = [(-1,0),(0,-1),(0,1),(1,0)]

	# now for each seed we give a number (1,2,3,..) its the 'color' of that region and its coordinates
    for regionlabel, (sy, sx) in enumerate(seeds, start=1):
        if labels[sy, sx] != 0: # if that pixel was painted by other region, saltatelo
            continue
        labels[sy, sx] = regionlabel #we paint the seed
        queue = deque([(sy, sx)]) #add to the waiting queue
        seedval = float(img[sy, sx]) #guarda el valor del gris inicial de esa semilla. Sirve por si elegimos el criterio seed
        total, count = seedval, 1  # sum of each channel, and size. sirve para calcular la media actual de la region

        while queue:
            y, x = queue.popleft() #take the fist pixel on the queue. El mas antiguo de la cola
            for dy, dx in neigh:	#see the neighbour
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] == 0:
                    # if the nwighour is inside the image
                    # and not yet painted 
                    v = float(img[ny, nx])
                    if is_similar(criterion, T, v, float(img[y, x]), seedval, total / count): #we ask if it looks alike the region
															# comparing its grey with the region's mean
                        labels[ny, nx] = regionlabel #we paint it with the region number
                        total += v
                        count += 1	# actualization of the counter
                        queue.append((ny, nx))	 #add to the queue for expanding its neighbours later
    return labels


def merge_regions(img, labels, Tmerge):
    # une dos regiones vecinas si se tocan y el promedio de brillo/intensidad de img en ambas regiones 
    # se parece lo suficiente (la diferencia entre sus medias es menor o igual que Tmerge)
    n = labels.max()
    means = [0] + [img[labels == i].mean() if (labels == i).any() else 0
                   for i in range(1, n + 1)]
    
    # means[i] es el valor medio de img en todos los píxeles que tienen etiqueta i

    h, w = labels.shape
    for y in range(h - 1):
        for x in range(w - 1):
            a = labels[y, x] # Toma la etiqueta actual y mira dos vecinos
            for b in (labels[y, x + 1], labels[y + 1, x]):
                # labels[y, x + 1]: el píxel de la derecha
                # labels[y + 1, x]: el píxel de abajo
                if a != b and a > 0 and b > 0 and abs(means[a] - means[b]) <= Tmerge:
                    # Sólo se unen si se cumplen las cosas a la vez:
                    #  a != b: son regiones distintas.
                    #  a > 0 and b > 0: ambas tienen etiqueta válida (no son 0).
                    #  abs(means[a] - means[b]) <= Tmerge: la diferencia entre sus medias no supera Tmerge
                    labels[labels == b] = a  # todos los píxeles que tenían etiqueta b pasan a tener la etiqueta a. A partir de ese momento quedan fusionados bajo el mismo número a
                    means[a] = img[labels == a].mean()
    return labels


def pick_seeds(img):
    """Shows the image; clic = seed, Right click = undo, Enter = end"""
    plt.imshow(img, cmap='gray') #abre la imagen en color gris
    plt.title("Clic = seed | Right click = undo  | Enter = end") #pone arriba las isntrucciones de uso
    clicks = plt.ginput(n=-1, timeout=0)  # captura clics. El n=-1 indica que admite un nº ilimitado de clics. Hasta que se pulse enter no para                 
    plt.close()
    seeds = [(int(round(y)), int(round(x))) for x, y in clicks]   # (x, y) -> (fila, col)
    print("Seeds:", ",".join(f"{r}:{c}" for r, c in seeds))
    return seeds

def doRegionMerging(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img = img[:, :, channel]

    T = float(dic_param.get('T', 15)) # tolerancia o umbral para crecer regiones
    name = dic_param.get('criterion', 'mean') # criterio de crecimiento
    conn = int(dic_param.get('conn', 8)) # conectividad de vecinos, 8 por defecto

    # seeds written as row:col,row:col
    if dic_param.get('seeds', 'pick') == 'pick':      # sin -seeds, o -seeds=pick
        seeds = pick_seeds(img)
    else:
        seeds = [tuple(int(v) for v in s.split(':')) for s in dic_param['seeds'].split(',')]
        # la semilla es un punto inicial (una coordenada) que tú eliges dentro de la imagen para decirle al 
        # algoritmo: "empieza a pintar aquí y ve contagiando a los píxeles de al lado que se parezcan.
        # convierte un texto como "10:20,50:60" en una lista de coordenadas (fila, columna): [(10, 20), (50, 60)].
           
    t0 = time.perf_counter()
    labels = region_growing(img, seeds, name, T, conn) # expande cada semilla formando regiones etiquetadas en labels
    if 'merge' in dic_param:
        labels = merge_regions(img, labels, float(dic_param['merge']))
    print(f"Regions: {len(np.unique(labels[labels > 0]))}   Time: {time.perf_counter() - t0:.3f}s")

    result = labels * (255 // max(labels.max(), 1)) # one grey level per region
    saveimage(result, dic_param.get('output', 'images_output/region.bmp'))
    return labels


# ---- Parameters -----

if len(sys.argv) == 1:
    print("No command line parameters given.\n")
    sys.exit()

if sys.argv[1] == '--help':
    show_help()
    sys.exit()

if len(sys.argv) == 2 and sys.argv[1] != '--help':
    print("Too few command line parameters given.\n")
    sys.exit()

command = sys.argv[1]
param = sys.argv[2:]



if command == '--histogram':
    doHistogram(param)

elif command == '--huniform':
    doHUniform(param)

elif command == '--cmean':
    cmean(param)
    
elif command == '--cvariance':
    cvariance(param)

elif command == '--cstdev':
    cstdev(param)
elif command == '--cvarcoi':
    cvarcoi(param)

elif command == '--casyco':
    casyco(param)

elif command == '--cflaco':
    cflaco(param)

elif command == '--cvarcoii':
    cvarcoii(param)

elif command == '--centropy':
    centropy(param)
elif command == '--convolution':
    doConvolution(param)

elif command == '--sexdetii':
    doSExDetII(param)


elif command == '--osobel':
    doSobel(param)
    
elif command == '--benchmark':
    doBenchmark(param)


elif command == '--dilation':
    doDilation(param)

elif command == '--erosion':
    doErosion(param)

elif command == '--opening':
    doOpening(param)

elif command == '--closing':
    doClosing(param)

elif command == '--hmt':
    doHMT(param)

elif command == '--skeleton':
    doSkeleton(param)

elif command == '--region':
    doRegionMerging(param)