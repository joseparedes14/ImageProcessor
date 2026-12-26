# ----- Libraries -----
from PIL import Image
import os
import sys
import time
import tracemalloc
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import cv2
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
Pixels outside the image are treated as background.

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
       -image=1          Saves the result as an image (only the value 1
                         enables it).
       -output=PATH      Path to save the result (only used with -image=1;
                         default: images_output/<operation>.bmp).

   The operations compute a boolean array. Without -image=1 nothing
   is saved or printed, so always use -image=1 to see the result.
   (--skeleton is the exception, see below.)

30. --dilation   31. --erosion   32. --opening   33. --closing
    Basic operations: A (+) B, A (-) B, (A (-) B) (+) B, (A (+) B) (-) B.

    Example:
        python app.py --closing -input=images_input/shapes.bmp -se=square -image=1


34. --hmt
    Hit-or-miss transform: (A (-) B1) AND (A^c (-) B2).
    Available elements (positions not listed are "don't care"):
        isolated   Isolated pixel (object pixel with all 8 neighbours
                   in the background).
        endpoint   Left end of a horizontal line: the pixel and its east
                   neighbour are object; N, NW, W, SW and S are background.
        corner     Top-left convex corner: the pixel, its east and south
                   neighbours are object; N, NW and W are background.

    Notes:
        Pixels whose element reaches outside the image are never
        detected, so objects touching the border are not matched there.

    Example:
        python app.py --hmt -input=images_input/shapes.bmp -se=isolated -image=1


35. --skeleton
    Morphological skeleton S(A) = union of S_k(A). It always saves the
    image (default images_output/skeleton.bmp) and does not need
    -image=1. It also prints the structural element, the threshold,
    the number of erosion iterations and the number of skeleton pixels.
    Accepts -se=cross|square (default: cross), -threshold, -channel,
    -invert and -output.

    Example:
        python app.py --skeleton -input=images_input/shapes.bmp -se=square


--------------------------------------------------
REGION GROWING (R1)
--------------------------------------------------

36. --region
    Segments an image with region growing from the given seeds.
    Each seed creates a region, and neighbours are added if they
    fulfil the homogeneity criterion. Optionally, touching regions
    with similar means are merged at the end.

    Required parameters:
        -input=PATH         Path to the input image.
        -seeds=r:c,r:c      Seeds as row:column, separated by commas
                            (no spaces). They must be inside the image.

    Optional parameters:
        -criterion=NAME     mean, seed or neighbor (default: mean).
                            mean     : pixel close to the current region mean.
                            seed     : pixel close to the seed value.
                            neighbor : pixel close to the neighbour that
                                       reached it.
                            Any other name makes no region grow.
        -T=NUMBER           Similarity threshold (default: 15).
        -conn=4|8           Connectivity (default: 8). Any value other
                            than 8 is treated as 4.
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
        Seeds are processed in order: each region grows completely
        before the next seed is used, and a seed that falls inside a
        region already created by a previous seed is skipped.

    Example:
        python app.py --region -input=images_input/lena.bmp -seeds=100:60,200:150 -criterion=seed -T=20 -merge=15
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


def to_binary(img, threshold=127, channel=0, invert=False):
    if img.ndim == 3:
        img = img[:, :, channel]

    binary = img > threshold

    if invert:
        binary = ~binary

    return binary


def dilation(A, B):
    height, width = A.shape
    result = np.zeros_like(A, dtype=bool)

    center_y, center_x = B.shape[0] // 2, B.shape[1] // 2

    for i, j in np.argwhere(B):
        dy, dx = i - center_y, j - center_x

        src_y0 = max(0, -dy)
        src_y1 = min(height, height - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(width, width - dx)

        dst_y0 = src_y0 + dy
        dst_y1 = src_y1 + dy
        dst_x0 = src_x0 + dx
        dst_x1 = src_x1 + dx

        result[dst_y0:dst_y1, dst_x0:dst_x1] |= \
            A[src_y0:src_y1, src_x0:src_x1]

    return result


def erosion(A, B):
    height, width = A.shape
    result = np.ones_like(A, dtype=bool)

    center_y, center_x = B.shape[0] // 2, B.shape[1] // 2

    for i, j in np.argwhere(B):
        dy, dx = i - center_y, j - center_x

        shifted = np.zeros_like(A, dtype=bool)

        src_y0 = max(0, dy)
        src_y1 = min(height, height + dy)
        src_x0 = max(0, dx)
        src_x1 = min(width, width + dx)

        dst_y0 = src_y0 - dy
        dst_y1 = src_y1 - dy
        dst_x0 = src_x0 - dx
        dst_x1 = src_x1 - dx

        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = \
            A[src_y0:src_y1, src_x0:src_x1]

        result &= shifted

    return result


def opening(A, B):
    return dilation(erosion(A, B), B)


def closing(A, B):
    return erosion(dilation(A, B), B)


def hit_or_miss(A, B1, B2):
    # HMT(A) = (A erosion B1) AND (A^c erosion B2); B1 (hit) and B2 (miss) must be disjoint
    if np.any(B1 & B2):
        raise ValueError("HMT: B1 (hit) and B2 (miss) must be disjoint")
    return erosion(A, B1) & erosion(~A, B2)


# Pairs (B1 = must be object, B2 = must be background); 0 in both = don't care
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
    name = dic_param.get(key, default).lower()
    if name not in STRUCTURAL_ELEMENTS:
        raise ValueError(
            f"Unknown structural element: {name}. "
            f"Available: {list(STRUCTURAL_ELEMENTS.keys())}"
        )
    return name, STRUCTURAL_ELEMENTS[name]


def save_binary(result, dic_param, default_output, force=False):
    # saves only if -image=1 (or force=True)
    if force or dic_param.get('image', '0') == '1':
        saveimage(result.astype(np.uint8) * 255,
                  dic_param.get('output', default_output))


def doDilation(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    name, B = get_structural_element(dic_param)

    result = dilation(A, B)

    save_binary(result, dic_param, 'images_output/dilation.bmp')
    return result


def doErosion(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    name, B = get_structural_element(dic_param)

    result = erosion(A, B)

    save_binary(result, dic_param, 'images_output/erosion.bmp')
    return result


def doOpening(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    name, B = get_structural_element(dic_param)

    result = opening(A, B)

    save_binary(result, dic_param, 'images_output/opening.bmp')
    return result


def doClosing(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)
    name, B = get_structural_element(dic_param)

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
    iterations = 0

    while np.any(current):
        eroded = erosion(current, B)            # computed only once
        opened = dilation(eroded, B)            # opening = dilation of the erosion
        skeleton |= current & ~opened           # S_k = current \ opening(current)
        current = eroded                        # next level: one more erosion
        iterations += 1


    return skeleton, iterations


def doSkeleton(params):
    dic_param = parse_params(params)

    img = readimage(dic_param['input'])

    channel = int(dic_param.get('channel', 0))
    invert = dic_param.get('invert', '0') == '1'

    se_name = dic_param.get('se', 'cross').lower()

    if se_name not in STRUCTURAL_ELEMENTS:
        raise ValueError(
            f"Unknown structural element: {se_name}. "
            f"Available: {list(STRUCTURAL_ELEMENTS.keys())}"
        )

    B = STRUCTURAL_ELEMENTS[se_name]

    threshold = int(dic_param.get('threshold', 127))
    A = to_binary(img, threshold, channel, invert)

    skeleton, iterations = morphological_skeleton(A, B)

    result = skeleton.astype(np.uint8) * 255

    output_path = dic_param.get(
        'output', 'images_output/skeleton.bmp'
    )

    saveimage(result, output_path)

    print(f"Structural element: {se_name}")
    print(f"Threshold: {threshold}")
    print(f"Erosion iterations: {iterations}")
    print(f"Skeleton pixels: {np.count_nonzero(skeleton)}")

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
    - conectivity: how many neighbours we look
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
        queue = deque([(sy, sx)]) #add to the waitint queue
        seedval = float(img[sy, sx])
        total, count = list(seedval), 1 # sum of each channel, and size

        while queue:
            y, x = queue.popleft() #take the fist pixel on the queue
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



def doRegionMerging(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img = img[:, :, channel]

    T = float(dic_param.get('T', 15)) # tolerancia o umbral para crecer regiones
    name = dic_param.get('criterion', 'mean') # criterio de crecimiento
    conn = int(dic_param.get('conn', 8)) # conectividad de vecinos, 8 por defecto
    

    # la semilla es un punto inicial (una coordenada) que tú eliges dentro de la imagen para decirle al 
    # algoritmo: "empieza a pintar aquí y ve contagiando a los píxeles de al lado que se parezcan.
    # convierte un texto como "10:20,50:60" en una lista de coordenadas (fila, columna): [(10, 20), (50, 60)].
    seeds = [tuple(int(v) for v in s.split(':')) for s in dic_param['seeds'].split(',')]

    t0 = time.perf_counter()
    labels = region_growing(img, seeds, name, T, conn) # expande cada semilla formando regiones etiquetadas en labels
    if 'merge' in dic_param:
        labels = merge_regions(img, labels, float(dic_param['merge']))
    print(f"Regions: {len(np.unique(labels[labels > 0]))}   Time: {time.perf_counter() - t0:.3f}s")

    
    # Pintar cada región de un gris distinto. 
    result = labels * (255 // max(labels.max(), 1))
    # Como las etiquetas (1, 2, 3...) son números pequeños y en una imagen de 8 bits se 
    # verían casi negras, multiplica labels por 255 // max(labels.max(), 1) para repartir 
    # distintos niveles de gris entre las regiones.
    
    saveimage(result, dic_param.get('output', 'images_output/region.bmp'))
    return labels


# ------ task 4 - T2: FFT with decimation in frequency domain ------

def is_power_of_two(n):
    # compra en binario el numero con el numero anterior y devuelve 0 solo si n tiene un unico bit a 1
    # 1 = 0001
    # 2 = 0010
    # 4 = 0100 ... 
    return n > 0 and (n & (n - 1)) == 0


def bit_reverse_indices(n):
    # rev[k] = k with its bits written backwards (needed to reorder the DIF output)
    bits = n.bit_length() - 1   #cuantos bits tiene un indice. Es decir, con 4 numeros, son 2 cifras 00, 01,10,11 por ejemplo, y en este caso n=4, bits=2
    k = np.arange(n)            # [0, 1, .., n-1]
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev |= ((k >> b) & 1) << (bits - 1 - b) #coge el bit b de cada indice, y lo coloca en la posición simetrica. 
        # Con n=2 hay un solo bit y sale [0,1]
        # con n=4 sale [0,2,1,3]
        # rev |= la añade a lo que ya habia en rev. | pone un 1 si alguno de los dos tiene un 1
        # k >> b: desplaza k hacia la derecha, para dejar la cifra número b al final
        # & 1:	compara los dos números cifra a cifra, y solo deja un 1 si los dos tienen un 1 en ese sitio
        # << (bits - 1 - b): la coloca en el lado contrario
    return rev


def fft_dif_axis(a, axis, inverse=False):
    """
    In-place 1D radix-2 FFT with decimation in frequency, applied to every
    row (axis=1) or every column (axis=0) of the complex C-contiguous matrix a.
    No normalization is applied here.

    One stage of the algorithm (size = length of the current sub-transform):
        X(2k)   = DFT_{size/2}{ x(n) + x(n + size/2) }
        X(2k+1) = DFT_{size/2}{ (x(n) - x(n + size/2)) * W_size^n }
    The two halves are overwritten with these values, so no extra array of
    full size is needed (only one temporary of half size per stage). After the
    last stage the result is in bit-reversed order and is reordered in place.
    """
    N = a.shape[axis]
    if N == 1:
        return a
    sign = 1 if inverse else -1
    W = np.exp(sign * 2j * np.pi * np.arange(N // 2) / N)   # W_N^n, computed once

    size = N
    while size > 1:
        half = size // 2
        w = W[::N // size]                                  # W_size^n = W_N^(n*N/size)
        if axis == 0:
            v = a.reshape(N // size, size, a.shape[1])      # view, not a copy
            top, bot = v[:, :half, :], v[:, half:, :]
            w = w[None, :, None]
        else:
            v = a.reshape(a.shape[0], N // size, size)
            top, bot = v[:, :, :half], v[:, :, half:]
            w = w[None, None, :]
        diff = top - bot                 # x(n) - x(n+size/2)
        top += bot                       # x(n) + x(n+size/2)
        np.multiply(diff, w, out=bot)    # (x(n) - x(n+size/2)) * W_size^n
        size = half

    # Bit-reversal reordering (swap each pair only once)
    rev = bit_reverse_indices(N)
    i = np.nonzero(np.arange(N) < rev)[0]
    j = rev[i]
    if axis == 0:
        tmp = a[i].copy(); a[i] = a[j]; a[j] = tmp
    else:
        tmp = a[:, i].copy(); a[:, i] = a[:, j]; a[:, j] = tmp
    return a


def fft2_dif(x, inverse=False):
    """Fast 2D (N x M) DFT / IDFT, DIF, scaled by 1/sqrt(N*M) in both directions."""
    a = np.array(x, dtype=np.complex128, order='C')         # copia compleja
    N, M = a.shape
    if not (is_power_of_two(N) and is_power_of_two(M)):
        raise ValueError(f"Fast FFT needs power-of-two dimensions")
    fft_dif_axis(a, 0, inverse)      # columnas
    fft_dif_axis(a, 1, inverse)      # filas
    a *= 1.0 / np.sqrt(N * M)        # /2
    return a


def dft_axis_slow(x, axis, inverse=False):
    """1D DFT of every column (axis=0) or row (axis=1), straight from the definition:
    X(k) = sum_n x(n) * W^(nk). One full sum per output index, O(N^2) operations."""
    N = x.shape[axis]
    # x.shape = (filas, columnas)
    n = np.arange(N) # el array de posiciones. Si N=4, n=[0,1,2,3]
    sign = 1 if inverse else -1 
    #el signo del exponente, -1 en la ida y +1 en la vuelta
    out = np.empty_like(x) #un hueco vacío del mismo tamaño para guardar X
    for k in range(N): #para cada frecuencia repetimos la fórmula
        w = np.exp(sign * 2j * np.pi * ((n * k) % N) / N)
        if axis == 0:
            out[k, :] = (w[:, None] * x).sum(axis=0)
            # w[:,None] crea una tabla de una columna
            # sum(axis=0) suma cada columna
            # out[k,:] ponemos en la fila k los valores de esa suma
        else:
            out[:, k] = (x * w[None, :]).sum(axis=1)
    return out


def dft2_slow(x, inverse=False):
    """Direct 2D DFT / IDFT from the definition, scaled by 1/sqrt(N*M)."""
    x = np.asarray(x, dtype=np.complex128) #convierte la imagen a numeros complejos
    N, M = x.shape
    return dft_axis_slow(dft_axis_slow(x, 0, inverse), 1, inverse) / np.sqrt(N * M)
    # 1. paso 1= dft_axis_slow(x, 0, inverse) --> axis=0: transforma las columnas
    # 2. paso 2= dft_axis_slow(paso1, 1, inverse) --> axis=1: transforma las filas de ese resultado
    # 3. paso 3 = paso2/ √(N·M)

def transform2d(x, method='fast', inverse=False):
    # Es el selector: 
    # - 'fast' llama a fft2_dif 
    # - 'slow' a dft2_slow
    # - cualquier otro valor da error.
    if method == 'slow':
        return dft2_slow(x, inverse)
    if method == 'fast':
        return fft2_dif(x, inverse)
    raise ValueError("-method must be 'fast' or 'slow'.")


def shift_spectrum(X):
    # Moves the zero frequency (0,0) to the centre of the image
    # La DFT deja la frecuencia cero en la esquina, y queremos verla en el centro.
    return np.roll(X, (X.shape[0] // 2, X.shape[1] // 2), axis=(0, 1))


def spectrum_image(X):
    # Centered log-magnitude, scaled to [0, 255]. Lo convierte a grises
    mag = np.log1p(np.abs(shift_spectrum(X))) #quitamos con np.abs los signos, y luego aplicamos el np.log1p (ln(1+valor)) 
    top = mag.max()
    return mag * (255.0 / top) if top > 0 else mag # escalamos, el mayor pasa a ser el blanco


def load_gray(dic_param):
    # Si es en color, se queda con un canal (el 0 por defecto)
    img = readimage(dic_param['input'])
    if img.ndim == 3:
        img = img[:, :, int(dic_param.get('channel', 0))]
    return img


def doFFT(params):
    dic_param = parse_params(params)
    method = dic_param.get('method', 'fast')
    img = load_gray(dic_param)

    t0 = time.perf_counter()
    X = transform2d(img, method, inverse=False)
    print(f"FFT ({method}) of {img.shape[1]}x{img.shape[0]}  Time: {time.perf_counter() - t0:.3f}s")

    np.save(dic_param.get('output', 'images_output/spectrum.npy'), X)
    if 'spectrum' in dic_param:
        saveimage(spectrum_image(X), dic_param['spectrum'])
    return X


def doIFFT(params):
    dic_param = parse_params(params)
    method = dic_param.get('method', 'fast')
    X = np.load(dic_param['input'])

    t0 = time.perf_counter()
    x = transform2d(X, method, inverse=True)
    print(f"IFFT ({method}) of {X.shape[1]}x{X.shape[0]}  Time: {time.perf_counter() - t0:.3f}s"
          f"   Max |imag|: {np.abs(x.imag).max():.2e}")

    saveimage(np.clip(np.rint(x.real), 0, 255), dic_param.get('output', 'images_output/ifft.bmp'))
    return x


def doSpectrum(params):
    # Solo calcula la transformada y guarda la imagen del espectro.
    # El espectro es la imagen vista por sus frecuencias: dice cuánto hay de cada onda en la imagen. Es el resultado X de la DFT
    # Magnitud |X|: cuánta cantidad hay de esa onda
    dic_param = parse_params(params)
    method = dic_param.get('method', 'fast')
    img = load_gray(dic_param)
    X = transform2d(img, method)
    saveimage(spectrum_image(X), dic_param.get('output', 'images_output/spectrum.png'))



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

if command == '--brightness':
    doBrightness(param)

elif command == '--contrast':
    doContrast(param)

elif command == '--negative':
    doNegative(param)

# Geometric transformations
elif command == '--hflip':
    doHorFlip(param)

elif command == '--vflip':
    doVerFlip(param)

elif command == '--dflip':
    doDiagonalFlip(param)

elif command == '--shrink':
    doShrink(param)

elif command == '--enlarge':
    doEnlargement(param)

# Noise removal
elif command == '--amean':
    doAMF(param)

elif command == '--mid':
    doMidpoint(param)

# Quality metrics
elif command == '--mse':
    doMSE(param)

elif command == '--pmse':
    doPMSE(param)

elif command == '--snr':
    doSNR(param)

elif command == '--psnr':
    doPSNR(param)

elif command == '--md':
    doMD(param)

# Histograms
elif command == '--histogram':
    doHistogram(param)

elif command == '--huniform':
    doHUniform(param)

# Image characteristics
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

# Linear / non-linear filtering
elif command == '--convolution':
    doConvolution(param)

elif command == '--sexdetii':
    doSExDetII(param)

elif command == '--osobel':
    doSobel(param)

elif command == '--benchmark':
    doBenchmark(param)

# Morphological operations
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

# Region growing
elif command == '--region':
    doRegionMerging(param)