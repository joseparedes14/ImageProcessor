from PIL import Image
import numpy as np
im = Image.open("lenabinarizada.bmp")
print(im.mode, np.unique(np.array(im.getdata())))
print(np.array(im.getdata()))