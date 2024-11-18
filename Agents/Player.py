
import pygame as pg

class Player:
    
    def __init__(self):
        pass

    def select_action(self):

        # By default do not move
        current_action = 0

        # Detect Key Presses
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return
            elif event.type == pg.KEYDOWN:  
                if event.key == pg.K_UP:
                    current_action = 1
                elif event.key == pg.K_RIGHT:
                    current_action = 2
                elif event.key == pg.K_DOWN:
                    current_action = 3
                elif event.key == pg.K_LEFT:
                    current_action = 4

        return current_action