# import pygame as pg

# from Utillity.Image_Util import load_image


# class Player(pg.sprite.Sprite):

#     def __init__(self, block_pos, window_params):

#         super().__init__()

#         self.BLOCK_SIZE = window_params["BLOCK_SIZE"]
#         self.WINDOW_WIDTH = window_params["WINDOW_WIDTH"]
#         self.WINDOW_HEIGHT = window_params["WINDOW_HEIGHT"]

#         self.image = load_image('player.png').convert_alpha()
#         self.image = pg.transform.scale(self.image, (self.BLOCK_SIZE, self.BLOCK_SIZE))

#         self.rect = self.image.get_rect()

#         # Set position
#         self.rect.x = block_pos[0] * self.BLOCK_SIZE
#         self.rect.y = block_pos[1] * self.BLOCK_SIZE

#         # Grid position
#         self.grid_pos = list(block_pos)

#     def move(self, direction):

#         if direction == "RIGHT" and self.grid_pos[0] < (self.WINDOW_WIDTH // self.BLOCK_SIZE) - 1:
#             self.grid_pos[0] += 1
#         elif direction == "LEFT" and self.grid_pos[0] > 0:
#             self.grid_pos[0] -= 1
#         elif direction == "UP" and self.grid_pos[1] > 0:
#             self.grid_pos[1] -= 1
#         elif direction == "DOWN" and self.grid_pos[1] < (self.WINDOW_HEIGHT // self.BLOCK_SIZE) - 1:
#             self.grid_pos[1] += 1

#         self.rect.x = self.grid_pos[0] * self.BLOCK_SIZE
#         self.rect.y = self.grid_pos[1] * self.BLOCK_SIZE
