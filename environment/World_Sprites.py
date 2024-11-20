import random
import pygame as pg

# Color Definitions
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

STATUS_COLOR = (50, 50, 50)
TEXT_COLOR = (255, 255, 255)

class World_Sprites():

    BLOCK_WIDTH = 10
    BLOCK_SIZE = 80

    WORLD_SEED = 1               # Random Seed

    WINDOW_WIDTH = BLOCK_WIDTH * BLOCK_SIZE    

    # Constants and calculated window params
    # window_params["HIGHWAY_HEIGHT"] = window_params["NUM_CAR_LANES"] + 1
    # window_params["AGENT_BLOCK_START"] = (5, window_params["HIGHWAY_HEIGHT"]) # Agent Start Position in Blocks
    # window_params["BLOCK_HEIGHT"] = window_params["HIGHWAY_HEIGHT"] + 2
    # window_params["BLOCK_WIDTH"] = 10
    # window_params["WINDOW_HEIGHT"] = window_params["BLOCK_HEIGHT"] * window_params["BLOCK_SIZE"]
    # window_params["WINDOW_WIDTH"] = window_params["BLOCK_WIDTH"] * window_params["BLOCK_SIZE"]


    def __init__(self, window_params):

        self.BLOCK_HEIGHT = window_params["NUM_CAR_LANES"] + 3
        self.HIGHWAY_BLOCK_HEIGHT = window_params["NUM_CAR_LANES"] + 1

        self.WINDOW_HEIGHT = self.BLOCK_HEIGHT * self.BLOCK_SIZE
        self.HIGHWAY_HEIGHT = self.HIGHWAY_BLOCK_HEIGHT*self.BLOCK_SIZE

        self.SCREEN = pg.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
        CLOCK = pg.time.Clock()

        self.agent_block_start = (5, self.HIGHWAY_BLOCK_HEIGHT)

        self.window_params = window_params

        # Variable Declarations
        self.score = 0
        self.font = pg.font.Font(None, 36)

        # Initialize Surfaces
        self.game_surface = pg.Surface((self.WINDOW_WIDTH, 
							            self.WINDOW_HEIGHT))

        self.status_surface = pg.Surface((self.WINDOW_WIDTH, self.BLOCK_SIZE))

        self.SCREEN.blit(self.status_surface, (0, 0))
        self.SCREEN.blit(self.game_surface, (0, self.BLOCK_SIZE))

        # Sprite Groups
        self.agent_group = pg.sprite.Group()
        self.highway_group = pg.sprite.Group()
        self.vehicle_group = pg.sprite.Group()

        # Fill groups with generated sprite objects
        self.initialize_agent()
        self.initialize_highway()
        self.initialize_vehicles()

        # Display Groups
        self.draw_groups()

        # if window_params["DISPLAY"]:
        pg.display.update()


    def update_world(self, agent_pos):
        
        # TODO:  Update Agent Position Here
        self.agent.update_pos(agent_pos[0]*self.BLOCK_SIZE, agent_pos[1]*self.BLOCK_SIZE)

        # Update Vehicle Position
        for vehicle in self.vehicle_group:
            vehicle.update_pos()

        # Render New Positions
        self.draw_groups()

    def update_score(self):
        # Update Score Here
        pass

    def draw_groups(self):
        
        self.game_surface.fill(WHITE)

        self.highway_group.draw(self.game_surface)
        self.vehicle_group.draw(self.game_surface)
        self.agent_group.draw(self.game_surface)
        self.draw_status_bar()

        self.SCREEN.blit(self.status_surface, (0, 0))
        self.SCREEN.blit(self.game_surface, (0, self.BLOCK_SIZE))

    def draw_status_bar(self):
        self.status_surface.fill((50, 50, 50))

        score_text = f"Score: {self.score}"
        score_surface = self.font.render(score_text, True, (255, 255, 255))
        score_rect = score_surface.get_rect(midleft=(10, self.BLOCK_SIZE/2))
        self.status_surface.blit(score_surface, score_rect)


    def initialize_agent(self):
 
        agent_start_pos = self.agent_block_start

        x_pos = agent_start_pos[0] * self.BLOCK_SIZE
        y_pos = agent_start_pos[1] * self.BLOCK_SIZE

        agent = Agent_Block(x_pos, y_pos, self.BLOCK_SIZE)

        self.agent = agent
        self.agent_group.add(agent)


    def initialize_highway(self):
        for x_pos in range(0, self.WINDOW_WIDTH, self.BLOCK_SIZE):
            for y_pos in range(0, self.WINDOW_HEIGHT, self.BLOCK_SIZE):
                highway_block = Highway_Block(x_pos, y_pos, self.BLOCK_SIZE)
                self.highway_group.add(highway_block)

    def initialize_vehicles(self):
        for vehicle_number, y_pos in enumerate(range(self.BLOCK_SIZE, self.HIGHWAY_HEIGHT, self.BLOCK_SIZE)):
            vehicle_block = MovingVehicle(y_pos, self.BLOCK_SIZE, self.BLOCK_WIDTH, vehicle_number, car_type=0)
            self.vehicle_group.add(vehicle_block)
        self.num_vehicles = len(self.vehicle_group)

    def check_collisions(self):
        if pg.sprite.spritecollide(self.agent, self.vehicle_group, False):
            return True
        return False


class Agent_Block(pg.sprite.Sprite):

    def __init__(self, x_pos, y_pos, BLOCK_SIZE):

        pg.sprite.Sprite.__init__(self)
        
        self.BLOCK_SIZE = BLOCK_SIZE
        self.image = load_image('player.png').convert_alpha()
        self.image = pg.transform.scale(self.image, (BLOCK_SIZE, BLOCK_SIZE))
        self.rect = self.image.get_rect()
        set_rect_pos(self.rect, x_pos, y_pos)

    def update_pos(self, x_pos, y_pos):
        set_rect_pos(self.rect, x_pos, y_pos)

    def get_block_pos(self):
        return (self.rect.centerx // self.BLOCK_SIZE, self.rect.centery // self.BLOCK_SIZE)


class Highway_Block(pg.sprite.Sprite):

    def __init__(self, x_pos, y_pos, BLOCK_SIZE):

        pg.sprite.Sprite.__init__(self)

        self.image = load_image('highway_block.png').convert_alpha()
        self.image = pg.transform.scale(self.image, (BLOCK_SIZE, BLOCK_SIZE))

        self.rect = self.image.get_rect()

        set_rect_pos(self.rect, x_pos, y_pos)


# TODO: Better seeding
class MovingVehicle(pg.sprite.Sprite):

    images = None
    num_vehicles = 0

    VEHICLE_SPEED_MIN = 30
    VEHICLE_SPEED_MAX = 50

    def __init__(self, y_pos, block_size, block_width, vehicle_number, car_type=0):
        
        self.vehicle_number = vehicle_number
    
        self.y_pos = y_pos
        random.seed(y_pos) # Figure a better way to seed

        super().__init__()
        
        self.BLOCK_SIZE = block_size
        self.BLOCK_WIDTH = block_width
        self.WINDOW_WIDTH = self.BLOCK_WIDTH * self.BLOCK_SIZE

        # Set Image
        if self.images is None:
            self.load_shared_images(self.BLOCK_SIZE)

        self.car_type = car_type % len(self.images['right'])

        # TODO: Decide on which lanes are left/right, need scheme (or random)
        direction = random.choice(['left', 'right'])
        self.image = self.images[direction][self.car_type]
        self.rect = self.image.get_rect()

        # Set Positions
        self.x_block_pos = random.randint(0, self.BLOCK_WIDTH)
        self.y_block_pos = y_pos // self.BLOCK_SIZE

        self.x_pos = self.x_block_pos * self.BLOCK_SIZE

        set_rect_pos(self.rect, self.x_block_pos*self.BLOCK_SIZE, self.y_block_pos*self.BLOCK_SIZE)

        # Set Velocity
        if direction == 'left':
            self.velocity = -random.randint(self.VEHICLE_SPEED_MIN, self.VEHICLE_SPEED_MAX) 
        elif direction == 'right':
            self.velocity = random.randint(self.VEHICLE_SPEED_MIN, self.VEHICLE_SPEED_MAX) 
        else:
            raise Exception("Velocity Direction Invalid for Moving Vehicle")


    def update_pos(self):
        
        # Apply Velocity
        self.x_pos = self.x_pos + self.velocity
        self.x_block_pos = self.x_pos // self.BLOCK_SIZE

        # Check if out of bounds
        if self.x_pos >= self.WINDOW_WIDTH:
            self.x_pos = 0
            self.x_block_pos = 0
        elif self.x_pos <= 0:
            self.x_pos = self.WINDOW_WIDTH - self.BLOCK_SIZE
            self.x_block_pos = self.BLOCK_WIDTH - 1

        # Update Position
        set_rect_pos(self.rect, self.x_block_pos*self.BLOCK_SIZE, self.y_block_pos*self.BLOCK_SIZE)
    
    def get_block_pos(self):
        return (self.x_block_pos, self.y_block_pos)

    # Class Methods
    @classmethod
    def load_shared_images(cls, BLOCK_SIZE):
        if cls.images is None:
            cls.images = {
				'right': [
					pg.transform.scale(load_image(f'car{i}.png').convert_alpha(),
									   (BLOCK_SIZE, BLOCK_SIZE))
					for i in range(1, 4)
				],
				'left': [
					pg.transform.scale(pg.transform.flip(load_image(f'car{i}.png').convert_alpha(), True, False),
									   (BLOCK_SIZE, BLOCK_SIZE))
					for i in range(1, 4)
				]
			}


    @classmethod
    def increment_vehicle_number(cls):
        cls.num_vehicles += 1
        return cls.num_vehicles


def load_image(file):
	
	"""loads an image, prepares it for play"""
	file = "./Environment/Imgs/" + str(file)

	try:
		surface = pg.image.load(file)
	except pg.error:
		raise SystemExit(f'Could not load image "{file}" {pg.get_error()}')
	return surface.convert()

def set_rect_pos(rect, x_pos, y_pos):
		
	rect.topleft = (x_pos, y_pos)
	rect.topright = (x_pos + rect.width, y_pos)
	rect.bottomleft = (x_pos, y_pos + rect.height)
	rect.bottomright = (x_pos + rect.width, y_pos + rect.height)


# def draw_status_bar(self):

#     self.status_surface.fill((50, 50, 50))

#     score_text = f"Score: {self.score}"
#     score_surface = self.status_font.render(score_text, True, TEXT_COLOR)
#     score_rect = score_surface.get_rect(midleft=(10, self.status_height/2))
#     self.status_surface.blit(score_surface, score_rect)