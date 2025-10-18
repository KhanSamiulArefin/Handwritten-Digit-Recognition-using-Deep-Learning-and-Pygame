import pygame, sys
from pygame.locals import *
import numpy as np
from keras.models import load_model
import cv2

# Window size
WINDOWSIZEX = 640
WINDOWSIZEY = 480

WHITE = (255,255,255)
BLACK = (0,0,0)
RED = (255,0,0)

BOUNDARYINC = 10
IMAGESAVE = False
PREDICT = True

MODEL = load_model("bestmodel.h5")

LABELS = {
    0:"Zero", 1:"One",
    2:"Two", 3:'Three',
    4:"Four", 5:'Five', 6:'Six',
    7:'Seven', 8:'Eight', 9:'Nine'
}

pygame.init()
FONT = pygame.font.Font("freesansbold.ttf", 18)
DISPLAYSURF = pygame.display.set_mode((WINDOWSIZEX, WINDOWSIZEY))
pygame.display.set_caption("Handwriting Recognition")
DISPLAYSURF.fill(BLACK)
pygame.display.update()

iswriting = False
number_xcord = []
number_ycord = []

while True:
    for event in pygame.event.get():
        if event.type == QUIT:
            pygame.quit()
            sys.exit()

        if event.type == MOUSEMOTION and iswriting:
            xcord, ycord = event.pos
            pygame.draw.circle(DISPLAYSURF, WHITE, (xcord, ycord), 4, 0)
            number_xcord.append(xcord)
            number_ycord.append(ycord)

        if event.type == MOUSEBUTTONDOWN:
            iswriting = True

        if event.type == MOUSEBUTTONUP:
            iswriting = False

            if number_xcord and number_ycord:
                number_xcord = sorted(number_xcord)
                number_ycord = sorted(number_ycord)

                rec_min_x, rect_max_x = max(number_xcord[0]-BOUNDARYINC,0), min(WINDOWSIZEX, number_xcord[-1]+BOUNDARYINC)
                rec_min_y, rect_max_y = max(number_ycord[0]-BOUNDARYINC,0), min(WINDOWSIZEY, number_ycord[-1]+BOUNDARYINC)

                img_arr = np.array(pygame.PixelArray(DISPLAYSURF))[rec_min_x:rect_max_x, rec_min_y:rect_max_y].T.astype(np.float32)

                if IMAGESAVE:
                    cv2.imwrite("image.png", img_arr)

                if PREDICT:
                    image = cv2.resize(img_arr, (28,28))
                    image = image / 255.0
                    image = image.reshape(1,28,28,1)
                    pred = MODEL.predict(image)
                    label = str(LABELS[np.argmax(pred)])

                    textSurface = FONT.render(label, True, RED, WHITE)
                    textRectObj = textSurface.get_rect()
                    textRectObj.left, textRectObj.bottom = rect_max_x, rect_max_y
                    DISPLAYSURF.blit(textSurface, textRectObj)

            number_xcord = []
            number_ycord = []

        if event.type == KEYDOWN and event.unicode == "n":
            DISPLAYSURF.fill(BLACK)

    pygame.display.update()
