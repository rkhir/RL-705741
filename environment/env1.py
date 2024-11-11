import math
import pygame as pg
import os
from typing import Tuple, List
import random

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

BLOCK_SIZE = 35
WINDOW_HEIGHT = 400
WINDOW_WIDTH = 400

root_dir = os.path.split(os.path.abspath(__file__))[0]


def load_image(file):
	"""loads an image, prepares it for play"""
	file = os.path.join(root_dir, "imgs", file)
	try:
		surface = pg.image.load(file)
	except pg.error:
		raise SystemExit(f'Could not load image "{file}" {pg.get_error()}')
	return surface.convert()


class Player(pg.sprite.Sprite):
	#images: List[pg.Surface] = []

	def __init__(self, pos):
		super().__init__()
		self.image = load_image('player.png').convert_alpha()
		self.image = pg.transform.scale(self.image, (BLOCK_SIZE, BLOCK_SIZE))
		#self.image.blit(, )
		self.rect = self.image.get_rect()
		# Set position
		self.rect.x = pos[0] * BLOCK_SIZE
		self.rect.y = pos[1] * BLOCK_SIZE
		# Grid position
		self.grid_pos = list(pos)

	def move(self, direction):
		old_pos = self.grid_pos.copy()

		if direction == "RIGHT" and self.grid_pos[0] < (WINDOW_WIDTH // BLOCK_SIZE) - 1:
			self.grid_pos[0] += 1
		elif direction == "LEFT" and self.grid_pos[0] > 0:
			self.grid_pos[0] -= 1
		elif direction == "UP" and self.grid_pos[1] > 0:
			self.grid_pos[1] -= 1
		elif direction == "DOWN" and self.grid_pos[1] < (WINDOW_HEIGHT // BLOCK_SIZE) - 1:
			self.grid_pos[1] += 1

		self.rect.x = self.grid_pos[0] * BLOCK_SIZE
		self.rect.y = self.grid_pos[1] * BLOCK_SIZE


class MovingObstacle(pg.sprite.Sprite):

	images = None

	@classmethod
	def load_shared_images(cls):
		if cls.images is None:
			cls.images = {
				'right': [
					pg.transform.scale(load_image(f'car{i}_right.png').convert_alpha(),
									   (BLOCK_SIZE, BLOCK_SIZE))
					for i in range(1, 4)
				],
				'left': [
					pg.transform.scale(load_image(f'car{i}_left.png').convert_alpha(),
									   (BLOCK_SIZE, BLOCK_SIZE))
					for i in range(1, 4)
				]
			}

	def __init__(self, y_block_pos, w0, car_type=0):
		super().__init__()
		if self.images is None:
			self.load_shared_images()

		self.car_type = car_type % len(self.images['right'])


		self.image = self.images['right'][self.car_type]
		self.rect = self.image.get_rect()

		self.y_block_pos = y_block_pos
		self.w0 = w0
		self.rect.y = y_block_pos * BLOCK_SIZE
		self.last_x = 0

	def update(self, frame):
		x_pos_float = abs(WINDOW_WIDTH*(math.cos(.005*frame + self.w0) + 1))/2
		new_x = int(x_pos_float/BLOCK_SIZE) * BLOCK_SIZE
		if new_x > self.last_x:
			self.image = self.images['right'][self.car_type]
		elif new_x < self.last_x:
			self.image = self.images['left'][self.car_type]
		self.rect.x = new_x
		self.last_x = new_x

class Game:
	def __init__(self):
		pg.init()
		self.status_height = 40

		self.screen = pg.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT + self.status_height))
		self.clock = pg.time.Clock()

		self.game_surface = pg.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
		self.status_surface = pg.Surface((WINDOW_WIDTH, self.status_height))

		self.grid_image = load_image('lanes2.png').convert_alpha()
		self.grid_image = pg.transform.scale(self.grid_image, (WINDOW_WIDTH, WINDOW_HEIGHT))

		MovingObstacle.load_shared_images()

		self.all_sprites = pg.sprite.Group()
		self.obstacles = pg.sprite.Group()
		self.player = Player((0, 1))

		self.all_sprites.add(self.player)
		self.create_obstacles()
		self.score = 0

		self.font = pg.font.Font(None, 36)

		self.status_color = (50, 50, 50)
		self.text_color = (255, 255, 255)
		self.frame = 0

	def draw_status_bar(self):
		self.status_surface.fill((50, 50, 50))

		score_text = f"Score: {self.score}"
		score_surface = self.font.render(score_text, True, (255, 255, 255))
		score_rect = score_surface.get_rect(midleft=(10, self.status_height/2))
		self.status_surface.blit(score_surface, score_rect)

	def create_obstacles(self):
		obstacle_positions = [
			(int(WINDOW_HEIGHT/(3*BLOCK_SIZE)), 2),
			(int(2*WINDOW_HEIGHT/(3*BLOCK_SIZE)), 6),
			(int(WINDOW_HEIGHT/BLOCK_SIZE-1), 8)
		]

		for i, (y_pos, w0) in enumerate(obstacle_positions):
			obstacle = MovingObstacle(y_pos, w0, i)
			self.obstacles.add(obstacle)
			self.all_sprites.add(obstacle)

	# todo: Do we need a grid? We might need it to draw each lane
	# instead of adding an entire image to the main display
	def draw_grid(self, offset_y=0):
		for y in range(0, WINDOW_HEIGHT, BLOCK_SIZE):
			for x in range(0, WINDOW_WIDTH, BLOCK_SIZE):
				pass
				#rect = pg.Rect(x, y + offset_y, BLOCK_SIZE, BLOCK_SIZE)
				#pg.draw.rect(self.screen, WHITE, rect, 1)
				#self.game_surface.blit(self.grid_image, (x, y))


	def check_collisions(self):
		if pg.sprite.spritecollide(self.player, self.obstacles, False):
			print(f"Collision!{self.player.grid_pos}")
			return True
		return False

	def run(self):
		while self.player.alive():
			for event in pg.event.get():
				if event.type == pg.QUIT:
					return
				elif event.type == pg.KEYDOWN:
					if event.key == pg.K_RIGHT:
						self.player.move("RIGHT")
					elif event.key == pg.K_LEFT:
						self.player.move("LEFT")
					elif event.key == pg.K_UP:
						#if self.player.grid_pos[1] > 1:
						self.player.move("UP")
					elif event.key == pg.K_DOWN:
						self.player.move("DOWN")
			self.obstacles.update(self.frame)
			if self.check_collisions():
				# return the final score?
				# todo: determine the final score criteria
				self.player.kill()

			self.screen.fill(WHITE)

			self.game_surface.fill(WHITE)
			self.draw_grid()

			self.game_surface.blit(self.grid_image, (0, 0))
			self.all_sprites.draw(self.game_surface)
			self.draw_status_bar()

			self.screen.blit(self.status_surface, (0, 0))
			self.screen.blit(self.game_surface, (0, self.status_height))

			pg.display.flip()
			self.frame += 1
			# todo: this functiuon should be in a loop for the driver training code
			# We need to impl the stat-transition
			# and convert the (x,y) positions on the player/obstetricales into states
		pg.quit()

if __name__ == "__main__":
	game = Game()
	game.run()