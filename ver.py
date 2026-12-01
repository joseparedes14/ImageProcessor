import sys
import matplotlib.pyplot as plt
from PIL import Image

img = Image.open(sys.argv[1]).convert('L')
plt.imshow(img, cmap='gray')
plt.title('Click 3 seeds')
pts = plt.ginput(3)                  # waits for 3 clicks
print(','.join(f"{int(round(y))}:{int(round(x))}" for x, y in pts))