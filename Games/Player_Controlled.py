import sys
import time
import pygame as pg
from Environment.Environment import Highway_Environment


def train_agent(exp_params, window_params):

	environment = Highway_Environment(window_params)
	

	for episode_number in range(0, exp_params["NUM_EPISODES"]):

		environment, trajectory_path = generate_episode(environment)
		
		final_state = trajectory_path[-1][0][0]




def generate_episode(environment):

	frame = 0
	game_end = False
	while not game_end:
		for event in pg.event.get():
			if event.type == pg.QUIT:
				return
			elif event.type == pg.KEYDOWN:  
				if event.key == pg.K_RIGHT:
					current_action = 0
				elif event.key == pg.K_LEFT:
					current_action = 1
				elif event.key == pg.K_UP:
					current_action = 2
				elif event.key == pg.K_DOWN:
					current_action = 3

		environment.update_sprite_locations()
		time.sleep(.01)

		# new_state, reward, game_end = environment.execute_action(current_action)

		pg.display.update()
		frame = frame + 1



	# def run(self):
	# 	while self.player.alive():
	# 		for event in pg.event.get():
	# 			if event.type == pg.QUIT:
	# 				return
	# 			elif event.type == pg.KEYDOWN:
	# 				if event.key == pg.K_RIGHT:
	# 					self.player.move("RIGHT")
	# 				elif event.key == pg.K_LEFT:
	# 					self.player.move("LEFT")
	# 				elif event.key == pg.K_UP:
	# 					#if self.player.grid_pos[1] > 1:
	# 					self.player.move("UP")
	# 				elif event.key == pg.K_DOWN:
	# 					self.player.move("DOWN")
	# 		self.obstacles.update(self.frame)
	# 		if self.check_collisions():
	# 			# return the final score?
	# 			# todo: determine the final score criteria
	# 			self.player.kill()

	# 		self.screen.fill(WHITE)

	# 		self.game_surface.fill(WHITE)
	# 		self.draw_grid()

	# 		self.game_surface.blit(self.grid_image, (0, 0))
	# 		self.all_sprites.draw(self.game_surface)
	# 		self.draw_status_bar()

	# 		self.screen.blit(self.status_surface, (0, 0))
	# 		self.screen.blit(self.game_surface, (0, self.status_height))

	# 		pg.display.flip()
	# 		self.frame += 1
	# 		# todo: this functiuon should be in a loop for the driver training code
	# 		# We need to impl the stat-transition
	# 		# and convert the (x,y) positions on the player/obstetricales into states
	# 	pg.quit()