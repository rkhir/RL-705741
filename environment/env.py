import sys
import math
import pygame

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)


BLOCK_SIZE = 40

WINDOW_HEIGHT = 400
WINDOW_WIDTH = 400


def main():

	global SCREEN, CLOCK
	pygame.init()
	SCREEN = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
	CLOCK = pygame.time.Clock()
	SCREEN.fill(WHITE)

	moving_obstacle1 = Moving_Obstacle(int(WINDOW_HEIGHT/(3*BLOCK_SIZE)), 2)
	moving_obstacle2 = Moving_Obstacle(int(2*WINDOW_HEIGHT/(3*BLOCK_SIZE)), 4)
	moving_obstacle3 = Moving_Obstacle(WINDOW_HEIGHT/BLOCK_SIZE-1, 6)

	frame = 0
	while True:

		SCREEN.fill(WHITE)

		drawGrid()
		moving_obstacle1.draw(frame)
		moving_obstacle2.draw(frame)
		moving_obstacle3.draw(frame)

		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				pygame.quit()
				sys.exit()

		pygame.display.update()
		frame = frame + 1

def drawGrid():
	for world_x_block in range(0, WINDOW_WIDTH, BLOCK_SIZE):
		for world_y_block in range(0, WINDOW_HEIGHT, BLOCK_SIZE):
			rect = pygame.Rect(world_x_block, world_y_block, BLOCK_SIZE, BLOCK_SIZE)
			pygame.draw.rect(SCREEN, BLACK, rect, 1)


class Moving_Obstacle():

	def __init__(self, y_block_pos, w0):
		self.direction = 1
		self.x_block_pos = 0
		self.y_block_pos = y_block_pos
		self.w0 = w0

	def get_pos(self, frame):
		self.calc_x_pos(frame)
		return self.x_block_pos, self.y_block_pos

	def calc_x_pos(self, frame):
		x_pos_float = abs(WINDOW_WIDTH*(math.cos(.005*frame + self.w0) + 1))/2
		x_block_pos = int(x_pos_float/BLOCK_SIZE)
		self.x_block_pos = x_block_pos

	def draw(self, frame):
		obstacle_pos = self.get_pos(frame)
		obstacle_rect = pygame.Rect(obstacle_pos[0]*BLOCK_SIZE, obstacle_pos[1]*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
		pygame.draw.rect(SCREEN, BLUE, obstacle_rect, 0)


if __name__ == "__main__":
	main()