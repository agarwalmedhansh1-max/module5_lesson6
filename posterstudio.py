import numpy as np
import cv2
import threading
rng = np.random.default_rng(6)
photo = rng.integers(0, 256, (6, 8, 3)).astype(np.uint8)
matte = np.zeros((6, 8)); matte[1:6, 3:6] = 1.0; matte[1:6, 2] = 0.5
STYLES = {name: np.random.default_rng(seed).normal(0, 1, (1, 1, 1, 100)).astype(np.float32)
          for name, seed in [("Comic", 1), ("Dream", 2), ("Neon", 3)]}
TIMES = {"camera picture": 0.033, "painting": 0.18, "cut-out": 0.1}

def poster_ai(content_image, style_numbers):
    if content_image.ndim != 4:
        raise ValueError(f"Invalid rank for input: content_image Got: {content_image.ndim} Expected: 4")
    if content_image.max() > 1:
        raise ValueError(f"content_image must be 0 to 1, got numbers up to {content_image.max():.0f}")
    colour = 1 / (1 + np.exp(-style_numbers.reshape(100)[:3]))
    return content_image * 0.4 + colour * 0.6


print("Photo:", photo.shape, " styles:", list(STYLES))

# ---------- PART 1: picture in ----------
print("\nPART 1: Ready for the AI")
x = photo.astype(np.float32) / 255.0

x = np.expand_dims(x, axis=0)
print("Shape: ", x.shape)
print("Smallest: ", round(x.min(),2))
print("Largest: ", round(x.max(), 2))

# ---------- PART 2: one network, any style ----------
print("\nPART 2: Three posters, one AI")
posters={}
for name, style_numbers in STYLES.items():
    result = poster_ai(x, style_numbers)
    result=result[0]
    result = np.clip(result*255, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    posters[name] = result
    average = result.mean(axis=(0,1)).round().astype(int)

    print(name, result.shape, average)

# ---------- PART 3: keep the student real ----------
print("\nPART 3: Dream poster, student kept real")
dream = posters["Dream"]

final = (photo*matte[:,:,None] + dream* (1-matte[:,:,None])).astype(np.uint8)

print("Room pixel: ", final[0,0] , photo[0,0], dream[0,0])
print("Student pixel: ", final[2,4], photo[2,4], dream[2,4])
print("Edge pixel: ", final[2,2], photo[2,2], dream[2,2])

count= np.all(final==photo, axis=2).sum()
print('Pixels exactly matching photo', count)

# ---------- PART 4: background threads ----------
print("\nPART 4: Pictures per second")

total_time = sum(TIMES.values())
print("Without threads:", round(1/total_time, 1), "pictures per second")

for name, time_taken in TIMES.items():
    rate = 1/time_taken
    print(name, ":", round(rate, 1), "pictures per second")