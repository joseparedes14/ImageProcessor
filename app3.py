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

def show_help():
    print("""
IMAGE PROCESSOR - HELP
======================

Usage:
    python app2.py --command -argument=value [...]

All image paths must point to valid image files.
For all operations, -input is required.
If -output is not given, the result is saved in images_output/
with a timestamped name (images_output/ must exist).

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
       python app2.py --histogram -input=images_input/lena.bmp -image=1 -output=images_output/hist.png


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
       python app2.py --huniform -input=images_input/lena.bmp -output=images_output/huniform.bmp -minimum=0 -maximum=255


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
       python app2.py --cmean -input=images_input/lena.bmp


4. --cvariance
   Calculates the variance of the brightness levels.

   Example:
       python app2.py --cvariance -input=images_input/lena.bmp


5. --cstdev
   Calculates the standard deviation (square root of the variance).

   Example:
       python app2.py --cstdev -input=images_input/lena.bmp


6. --cvarcoi
   Calculates the variation coefficient I (standard deviation
   divided by the mean).

   Notes:
       Returns NaN if the mean is zero.

   Example:
       python app2.py --cvarcoi -input=images_input/lena.bmp


7. --casyco
   Calculates the asymmetry coefficient (skewness) of the histogram.

   Notes:
       Returns NaN if the standard deviation is zero.

   Example:
       python app2.py --casyco -input=images_input/lena.bmp


8. --cflaco
   Calculates the flattening coefficient (excess kurtosis)
   of the histogram.

   Notes:
       Returns NaN if the standard deviation is zero.

   Example:
       python app2.py --cflaco -input=images_input/lena.bmp


9. --cvarcoii
   Calculates the variation coefficient II (sum of the squared
   histogram values).

   Example:
       python app2.py --cvarcoii -input=images_input/lena.bmp


10. --centropy
    Calculates the information source entropy of the image,
    in bits.

    Example:
        python app2.py --centropy -input=images_input/lena.bmp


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
        python app2.py --convolution -input=images_input/lena.bmp -output=images_output/conv.bmp -mask=SW

12. --sexdetii
    Optimized version of the convolution with mask S. It uses
    row sums and vectorized operations, producing the same
    result as --convolution much faster.

    Required parameters:
        -input=PATH       Path to the input image.

    Optional parameters:
        -output=PATH      Path to save the processed image.

    Example:
        python app2.py --sexdetii -input=images_input/lena.bmp -output=images_output/sexdetii.bmp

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
        python app2.py --osobel -input=images_input/lena.bmp -output=images_output/sobel.bmp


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
        python app2.py --benchmark -input=images_input/lena.bmp,images_input/boat.bmp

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
       -invert=1         Swaps object and background.
       -image=1          If present, saves the result as an image.
       -output=PATH      Path to save the result (only used with -image=1;
                         default: images_output/<operation>.bmp).

   All of them return the resulting boolean array.

15. --dilation   16. --erosion   17. --opening   18. --closing
    Basic operations: A (+) B, A (-) B, (A (-) B) (+) B, (A (+) B) (-) B.

    Example:
        python app2.py --closing -input=images_input/shapes.bmp -se=square -image=1

19. --hmt
    Hit-or-miss transform: (A (-) B1) AND (A^c (-) B2).

    Example:
        python app2.py --hmt -input=images_input/shapes.bmp -se=isolated -image=1

20. --skeleton
    Morphological skeleton S(A) = union of S_k(A). It always saves the
    image (default images_output/skeleton.bmp).

    Example:
        python app2.py --skeleton -input=images_input/shapes.bmp -se=square

--------------------------------------------------
REGION GROWING (R1)
--------------------------------------------------

15. --region
    Segments an image with region growing from the given seeds.
    Each seed creates a region, and neighbours are added if they
    fulfil the homogeneity criterion. Optionally, touching regions
    with similar means are merged at the end.

    Required parameters:
        -input=PATH         Path to the input image.
        -seeds=r:c,r:c      Seeds as row:column, separated by commas.

    Optional parameters:
        -criterion=NAME     mean, seed or neighbor (default: mean).
        -T=NUMBER           Similarity threshold (default: 15).
        -conn=4|8           Connectivity (default: 8).
        -merge=NUMBER       Threshold for the final merging
                            (if absent, no merging).
        -output=PATH        Path to save the result
                            (default: images_output/region.bmp).

    Example:
        python app2.py --region -input=images_input/lena.bmp -seeds=100:60,200:150 -criterion=seed -T=20 -merge=15


""")

L = 256

# ---------- LOADING AND SAVING IMAGES ----------
def readimage(path):
    im = Image.open(path)
    arr = np.array(im.getdata())
    if arr.ndim == 1: 
        numColorChannels = 1
        arr = arr.reshape(im.size[1], im.size[0])
    else:
        numColorChannels = arr.shape[1]
        arr = arr.reshape(im.size[1], im.size[0], numColorChannels)
    return arr.astype(np.uint8)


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
    # devuelve el vector de 256 valores, dividido entre el nº de píxeles
    # entonces histogram[m] = H(m)/N
    
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])

    s = np.zeros_like(histogram)
    # es la tabla de transformación.
    # creamos un vector de 256 ceros, s[f] será el brillo 
    # nuevo para el brillo antiguo f

    minimum = int(dic_param.get('minimum', 0))
    maximum = int(dic_param.get('maximum', L-1)) #L-1=255
    # los convierte a int porque el parseparam los devuelve str

    if not (0 <= minimum < maximum < L):
        raise ValueError("Invalid minimum or maximum values")

    # cálculo de la tabla
    for i in range(len(s)):
        s[i] = (maximum-minimum)*np.sum(histogram[0:i+1]) + minimum
        # histogram[0:i+1] son los valores H(0)/N ... H(i)/N
    s = np.round(s).astype(np.uint8)
    # redondea al entero mas cercano y convierte e uint8,
    # porque los brillos son enteros de 0 a 255

    img_enhanced = np.copy(img)

    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img_enhanced[:, :, channel] = s[img[:, :, channel]]
        #aplicamos a toda la imágen de gole.
        # si es en color, solo se transforma el channel elegido
        # s[img] sustituye cada pixel por s[valor_del_pixel]
    else:
        img_enhanced = s[img]
        # transforma toda la imagen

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
    x = readimage(dic_param['input']).astype(np.int32)   # int32: no uint8 wrap-around

    P, Q = x.shape[0], x.shape[1]
    g = x.copy()                                          # borders = original pixels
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
    # join two touching regions if their means differ <= Tmerge
    n = labels.max()
    means = [0] + [img[labels == i].mean() if (labels == i).any() else 0
                   for i in range(1, n + 1)]
    h, w = labels.shape
    for y in range(h - 1):
        for x in range(w - 1):
            a = labels[y, x]
            for b in (labels[y, x + 1], labels[y + 1, x]):   # right and down
                if a != b and a > 0 and b > 0 and abs(means[a] - means[b]) <= Tmerge:
                    labels[labels == b] = a                  # b becomes a
    return labels



def doRegionMerging(params):
    dic_param = parse_params(params)
    img = readimage(dic_param['input'])
    if img.ndim == 3:
        channel = int(dic_param.get('channel', 0))
        img = img[:, :, channel]

    T = float(dic_param.get('T', 15))
    name = dic_param.get('criterion', 'mean')
    conn = int(dic_param.get('conn', 8))

    # seeds written as row:col,row:col
    seeds = [tuple(int(v) for v in s.split(':')) for s in dic_param['seeds'].split(',')]

    t0 = time.perf_counter()
    labels = region_growing(img, seeds, name, T, conn)
    if 'merge' in dic_param:
        labels = merge_regions(img, labels, float(dic_param['merge']))
    print(f"Regions: {len(np.unique(labels[labels > 0]))}   Time: {time.perf_counter() - t0:.3f}s")

    result = labels * (255 // max(labels.max(), 1))     # one grey level per region
    saveimage(result, dic_param.get('output', 'images_output/region.bmp'))
    return labels

def doBinarize(params):
    dic_param = parse_params(params)
    A = load_binary_input(dic_param)          # misma ruta que usan las demás operaciones

    img = readimage(dic_param['input'])       # lectura cruda de tu programa
    print("shape:", img.shape, " dtype:", img.dtype)
    print("valores únicos leídos:", np.unique(img)[:10])
    print(f"Object: {A.mean() * 100:.2f} %  ({np.count_nonzero(A)} pixels)")

    save_binary(A, dic_param, 'images_output/binarized.bmp', force=True)
    return A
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

elif command == '--binarize':
    doBinarize(param)