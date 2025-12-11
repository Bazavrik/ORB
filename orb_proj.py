import cv2
import tkinter as tk
import numpy as np

root = tk.Tk()
root.title("ORB")
canvas = tk.Canvas(root, width=200, height=5, highlightthickness=1)
canvas.pack()
N = 20

def lenght(points):
    leng = 0
    current = points[0]
    for i in points[1:]:
        leng += ((i[0]-current[0])**2 + (i[1]-current[1])**2)**0.5
        current = i
    return leng

def process_pair1(path1, path2):
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:
        raise FileNotFoundError("В названии файлов ошибка или таких нет")

    orb = cv2.ORB_create(
        nfeatures=1000,     
        scaleFactor=1.2,   
        nlevels=5)

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    matches = sorted(matches, key=lambda x: x.distance)
    best_matches = matches[:30]
    matched_img = cv2.drawMatches(
        img1, kp1,
        img2, kp2,
        best_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    cv2.namedWindow("ORB matches", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ORB matches", 1200, 400)           
    cv2.imshow('ORB matches', matched_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def process_pair2(path1, path2):
    img1 = cv2.imread(path1)
    img2 = cv2.imread(path2)
    if img1 is None or img2 is None:
        raise FileNotFoundError("В названии файлов ошибка или таких нет")

    orb = cv2.ORB_create(
        nfeatures=1000,
        scaleFactor=1.2,
        nlevels=5
    )

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    coords_img1 = [kp1[matches[i].queryIdx].pt for i in range(N)]
    coords_img2 = [kp2[matches[i].trainIdx].pt for i in range(N)]

    scale = lenght(coords_img1)/lenght(coords_img2)
    print('scale:',  scale)
    img2_scaled = cv2.resize(img2, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    point1 = [int(sum(p[0] for p in coords_img1) / N), int(sum(p[1] for p in coords_img1) / N)]
    point2 = [int(sum(p[0]*scale for p in coords_img2) / N), int(sum(p[1]*scale for p in coords_img2) / N)]

    offset = [point1[0] - point2[0], point1[1] - point2[1]]

    h1, w1 = img1.shape[:2]
    h2, w2 = img2_scaled.shape[:2]

    H = int(max(h1, h1 + h2*1.5))
    W = int(max(w1, w1 + w2*1.5))
    h = int(h2*0.75)
    w = int(w2*0.75)

    canvas_img = np.zeros((H, W, 3), dtype=np.uint8)
    canvas_img[h:h + h1, w:w + w1] = img1
    canvas_img[h + offset[1]:h + offset[1] + h2, 
               w + offset[0]:w + offset[0] + w2] = img2_scaled

    canvas_small = cv2.resize(canvas_img, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)
    cv2.imshow("Result", canvas_small)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def clik1():
    process_pair1('1.jpg', '2.jpg')
def clik2():
    process_pair1('actual1.jpg', 'actual2.jpg')
def clik3():
    process_pair2('actual1.jpg', 'actual2.jpg')
def clik4():
    process_pair2('ver21.jpg', 'ver22.jpg')
def clik5():
    process_pair2('ver31.jpg', 'ver32.jpg')

button1 = tk.Button(root, text="Different angle", command=clik1)
button2 = tk.Button(root, text="Separeted photo1", command=clik2)
button3 = tk.Button(root, text="Separeted photo2", command=clik3)
button4 = tk.Button(root, text="Scale satisfaction", command=clik4)
button5 = tk.Button(root, text="Panorama", command=clik5)
button1.pack()
button2.pack()
button3.pack()
button4.pack()
button5.pack()

root.mainloop()
