import sys
import math
import pygame as pg
import random
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)


BLOCK_SIZE = 40

WINDOW_HEIGHT = 400
WINDOW_WIDTH = 400


def main():

	global SCREEN, CLOCK
	pg.init()
	SCREEN = pg.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
	CLOCK = pg.time.Clock()
	SCREEN.fill(WHITE)

	moving_obstacle1 = MovingObstacle(int(WINDOW_HEIGHT/(3*BLOCK_SIZE)), 2)
	moving_obstacle2 = MovingObstacle(int(2*WINDOW_HEIGHT/(3*BLOCK_SIZE)), 6)
	moving_obstacle3 = MovingObstacle(WINDOW_HEIGHT/BLOCK_SIZE-1, 8)
	player = Player(SCREEN)
	frame = 0
	display = True
	while display:

		SCREEN.fill(WHITE)

		draw_grid()
		moving_obstacle1.draw(frame)
		moving_obstacle2.draw(frame)
		moving_obstacle3.draw(frame)

		for event in pg.event.get():
			if event.type == pg.QUIT:
				display = False
				#pg.quit()
				#sys.exit()
		player.draw()
		player.handle_input()
		player.draw()
		pg.display.update()
		frame = frame + 1


def draw_grid():
	for world_x_block in range(0, WINDOW_WIDTH, BLOCK_SIZE):
		for world_y_block in range(0, WINDOW_HEIGHT, BLOCK_SIZE):
			rect = pg.Rect(world_x_block, world_y_block, BLOCK_SIZE, BLOCK_SIZE)
			pg.draw.rect(SCREEN, BLACK, rect, 1)


class MovingObstacle:#(pg.sprite.Sprite):

	#def __init__(self, *groups):
	def __init__(self, y_block_pos, w0):
		#pg.sprite.Sprite.__init__(self, *groups)
		self.direction = 1
		self.x_block_pos = 0
		self.y_block_pos = y_block_pos
		self.w0 = w0

	def get_pos(self, frame):
		self.calc_x_pos(frame)
		return self.x_block_pos, self.y_block_pos

	def calc_x_pos(self, frame):
		x_pos_float = abs(WINDOW_WIDTH*(math.cos(.005*frame + self.w0) + 1))/2
		self.x_block_pos = int(x_pos_float/BLOCK_SIZE)

	#def update(self, *args, **kwargs):
	def draw(self, frame):
		obstacle_pos = self.get_pos(frame)

		obstacle_rect = pg.Rect(obstacle_pos[0]*BLOCK_SIZE, obstacle_pos[1]*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
		pg.draw.rect(SCREEN, BLUE, obstacle_rect, 0)


class Player:
	def __init__(self, surface):
		self.surface = surface
		# Initialize position in grid coordinates
		self.block_x = 1  # Start at 1st block
		self.block_y = 1  # Start at 1st block
		# Calculate pixel position based on block size
		self.pos = (self.block_x * BLOCK_SIZE, self.block_y * BLOCK_SIZE)

	def draw(self):
		# Create a rectangle that fills the entire grid square
		player_rect = pg.Rect(
			self.pos[0],          # x position
			self.pos[1],          # y position
			BLOCK_SIZE,           # width
			BLOCK_SIZE            # height
		)
		# Draw filled rectangle (use 0 as last parameter for filled)
		pg.draw.rect(self.surface, (0, 255, 0), player_rect, 0)

	def move(self, target):
		# Convert pixel coordinates to grid coordinates
		self.block_x = target[0] // BLOCK_SIZE
		self.block_y = target[1] // BLOCK_SIZE
		# Update position in pixels
		self.pos = (self.block_x * BLOCK_SIZE, self.block_y * BLOCK_SIZE)

	def handle_input(self):
		keys = pg.key.get_pressed()
		print(f"x= {self.block_x}, y = {self.block_x}")
		if keys[pg.K_LEFT] and self.block_x > 0:
			self.block_x -= 0.5
		if keys[pg.K_RIGHT] and self.block_x < (WINDOW_WIDTH // BLOCK_SIZE) - 1:
			self.block_x += 0.5
		if keys[pg.K_UP] and self.block_y > 0:
			self.block_y -= 0.5
		if keys[pg.K_DOWN] and self.block_y < (WINDOW_HEIGHT // BLOCK_SIZE) - 1:
			self.block_y += 0.5
		self.pos = (self.block_x * BLOCK_SIZE, self.block_y * BLOCK_SIZE)


if __name__ == "__main__":
	main()
	x_pos_float = abs(WINDOW_WIDTH*(math.cos(.005*6 + 2) + 1))/2
	x_block_pos = int(x_pos_float/BLOCK_SIZE)
	#print(x_pos_float)
	#print(x_block_pos)