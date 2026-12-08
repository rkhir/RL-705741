from Environment.World_Sprites import World_Sprites
import numpy as np

# Color Definitions

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)

STATUS_COLOR = (50, 50, 50)
TEXT_COLOR = (255, 255, 255)


class Highway_Environment:

    def __init__(self, window_params):

        self.goal_reward = ((window_params["NUM_CAR_LANES"] + 3) * 2) * 10

        self.collision_reward = -40 #self.goal_reward  # Reward when vehicle is hit

        self.move_reward = -1  # Reward when a square is traversed (no terminal state reached)

        self.window_params = window_params

        self.score = 0
        self.frame = 0
        self.goal_y_val = 0

        # Need to initialize world in order to set the number of states
        self.world_sprites = World_Sprites(window_params)
        self.set_num_states()

        self.BLOCK_WIDTH = self.world_sprites.BLOCK_WIDTH
        self.BLOCK_HEIGHT = self.world_sprites.BLOCK_HEIGHT

        # Actions Encoded as Integers
        # 0 - Stay Put, 1-Up, 2-Right, 3-Down, 4-Left
        self.actions = {0: (0, 0), 1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}

        # Initialize Environment
        self.reset()
        self.method_map = {
            'aware': self.aware,
            'none_aware': self.none_aware
        }
    def reset(self):
        self.win = False
        self.world_sprites = World_Sprites(self.window_params)
        state_index = self.get_state_index()
        return state_index


    def set_num_states(self):
        """
        Determines number of states by taking the total possible states
        and eliminating states that are not used by the Q-Function.

        This includes states where the X-Y position doesn't exist because
        the world y value is set below 9 and doesn't use it's entire bit.

        The goal states are excluded as well which includes the goal and
        a state for each collision.
        """

        # Add digits based on vehicle x positions
        num_states_str = ""
        for vehicle_x_index in self.world_sprites.vehicle_group:
            num_states_str = num_states_str + "9"

        # Add digits based on agents xy position
        total_num_states = num_states_str + "9" + "9"
        total_num_states = int(total_num_states)

        # Get the unused Y-States
        unused_states = int(str(9 - self.window_params["NUM_CAR_LANES"]))

        # Number of goal states is equal to an entire width of blocks
        # at the finish line
        num_goal_states = self.world_sprites.BLOCK_WIDTH

        # A collision can occur at any block coordinate within the car lanes
        num_collision_states = (
            self.world_sprites.BLOCK_WIDTH * self.window_params["NUM_CAR_LANES"]
        )

        # Calculate used states: Remove Terminal States and unused states
        # These are states that actions can be taken from
        total_used_states = (
            total_num_states - unused_states - num_goal_states - num_collision_states
        )

        self.total_num_states = total_num_states
        self.total_used_states = total_used_states

        # Set State Param Dict Values
        self.state_params = {}
        self.state_params["total_num_states"] = total_num_states
        self.state_params["total_used_states"] = total_used_states
        self.state_params["goal_y_value"] = self.goal_y_val

    # print("     Total Number of States: {}".format(total_num_states))
    # print("Total Number of Used States: {}".format(total_used_states))

    def update_sprite_locations(self, new_agent_block_pos):
        """
        Function to call world sprites update world function and update the
        agent's position. The update world function takes care of
        updating the vehicle positions.
        """
        self.world_sprites.update_world(new_agent_block_pos)

    def execute_action(self,  method_name, action: int):
        return self.method_map[method_name](action)

    def aware(self, action: int):
        """
        Applies the action selected by the agent to the enviornment. The new position is
        applied to the agent and then collisions with vehicles are checked.

        """
        # Get Current State
        world = self.world_sprites
        agent = world.agent
        agent_block_pos = agent.get_block_pos()

        # Add Action Values to Position
        action_values = self.actions[action]
        new_agent_block_pos = [
            agent_block_pos[0] + action_values[0],
            agent_block_pos[1] + action_values[1],
        ]

        # Do not allow agent to go out of boundaries
        if new_agent_block_pos[0] < 0:
            new_agent_block_pos[0] = 0
        if new_agent_block_pos[1] < 0:
            new_agent_block_pos[1] = 0
        if new_agent_block_pos[0] >= self.world_sprites.BLOCK_WIDTH - 1:
            new_agent_block_pos[0] = self.world_sprites.BLOCK_WIDTH - 1
        if new_agent_block_pos[1] >= self.world_sprites.BLOCK_HEIGHT - 2:
            new_agent_block_pos[1] = self.world_sprites.BLOCK_HEIGHT - 2

        self.update_sprite_locations(new_agent_block_pos)

        new_distance_to_cars = self.get_distances_to_cars(new_agent_block_pos)
        reward = -0.1
        (nearest_car_dist, is_approaching) = min(new_distance_to_cars, key=lambda x: x[0])
        if is_approaching:
            if nearest_car_dist == 1:
                reward -= 1.0
            elif nearest_car_dist <= 2:
                reward -= 0.5
        else:
            if nearest_car_dist >= 2 and new_agent_block_pos[1] != self.world_sprites.HIGHWAY_BLOCK_HEIGHT:
                reward += 0.2
        if new_agent_block_pos[1] == self.world_sprites.HIGHWAY_BLOCK_HEIGHT:
            reward -=1
        #distance_to_goal = abs(self.goal_y_val - new_agent_block_pos[1])
        #progress_reward = 0.03 * (self.world_sprites.BLOCK_HEIGHT - distance_to_goal) / self.world_sprites.BLOCK_HEIGHT
        #reward += progress_reward
        reward += 0.001 * - new_agent_block_pos[1]

        #for prev_dist, curr_dist in zip(prev_distance_to_cars, new_distance_to_cars):
        #    if curr_dist > prev_dist:
        #        reward += 0.02  # Reward for increasing distance from cars

        # Check collision of agent with the vehicles
        collision = self.world_sprites.check_collisions()

        if collision:
            # Vehicle collision, terminal state yielding negative reward
            game_end = True
            reward += self.collision_reward
        elif new_agent_block_pos[1] == self.goal_y_val:
            # Goal reached, terminal state yielding positive reward
            game_end = True
            self.win = True
            reward = self.goal_reward
        else:
            # New square reached, non-terminal
            game_end = False

        # Get the state index of the new world state
        new_state_index = self.get_state_index()

        return new_state_index, reward, game_end, (nearest_car_dist, is_approaching)

    def none_aware(self, action: int):

        # Get Current State
        world = self.world_sprites
        agent = world.agent
        agent_block_pos = agent.get_block_pos()

        # Add Action Values to Position
        action_values = self.actions[action]
        new_agent_block_pos = [
            agent_block_pos[0] + action_values[0],
            agent_block_pos[1] + action_values[1],
            ]

        # Do not allow agent to go out of boundaries
        if new_agent_block_pos[0] < 0:
            new_agent_block_pos[0] = 0
        if new_agent_block_pos[1] < 0:
            new_agent_block_pos[1] = 0
        if new_agent_block_pos[0] >= self.world_sprites.BLOCK_WIDTH - 1:
            new_agent_block_pos[0] = self.world_sprites.BLOCK_WIDTH - 1
        if new_agent_block_pos[1] >= self.world_sprites.BLOCK_HEIGHT - 2:
            new_agent_block_pos[1] = self.world_sprites.BLOCK_HEIGHT - 2

        self.update_sprite_locations(new_agent_block_pos)
        new_distance_to_cars = self.get_distances_to_cars(new_agent_block_pos)

        # Check collision of agent with the vehicles
        collision = self.world_sprites.check_collisions()

        if collision:
            # Vehicle collision, terminal state yielding negative reward
            game_end = True
            reward = self.collision_reward
        elif new_agent_block_pos[1] == self.goal_y_val:
            # Goal reached, terminal state yielding positive reward
            game_end = True
            self.win = True
            reward = self.goal_reward
        else:
            # New square reached, non-terminal
            game_end = False
            reward = self.move_reward

        # Get the state index of the new world state
        new_state_index = self.get_state_index()

        return new_state_index, reward, game_end, new_distance_to_cars[0]

    def get_state_index(self):
        """
        If we keep block X and Y less than than, then state-transition
        becomes alot easier. There is still an enormous amount of states
        in a 9x9 grid.
        """


        state_index_str = ""

        # Begin the state index representation with a set of
        # integers each indicating the x-pos of a vehicle.
        for vehicle in self.world_sprites.vehicle_group:
            block_x_pos = vehicle.get_block_pos()[0]
            block_x_pos = self.add_leading_zeros(
                str(block_x_pos), self.world_sprites.BLOCK_WIDTH - 1
            )
            state_index_str = state_index_str + str(block_x_pos)

        # The final two digits will represent the x and y position of the agent respectively
        agent_block_pos = self.world_sprites.agent.get_block_pos()
        agent_x_block_pos = self.add_leading_zeros(
            str(agent_block_pos[0]), self.world_sprites.BLOCK_WIDTH - 1
        )

        agent_y_block_pos = self.add_leading_zeros(
            str(agent_block_pos[1]), self.world_sprites.HIGHWAY_BLOCK_HEIGHT - 1
        )

        state_index_str = (
            state_index_str + str(agent_x_block_pos) + str(agent_y_block_pos)
        )

        return state_index_str

    def add_leading_zeros(self, block_pos_str, block_pos_ub):
        while len(block_pos_str) < len(str(block_pos_ub)):
            block_pos_str = "0" + block_pos_str
        return block_pos_str

    def get_distances_to_cars(self, agent_pos):
        distances = []
        agent_x, agent_y = agent_pos

        for vehicle in self.world_sprites.vehicle_group:
            # Skip vehicles not in the same lane
            if agent_y != vehicle.y_block_pos:
                continue

            # Get current and next vehicle positions
            current_x = vehicle.x_block_pos
            _, next_x = vehicle.update_pos(is_agent_asking=True)
            if agent_x in [1,0,2 ,9,8, 7]:
                if current_x in [1,0,2 ,9,8, 7]:
                    x =1

        # Calculate direct and wraparound distances
            direct_distance = abs(agent_x - current_x)
            current_wrap_distance = vehicle.BLOCK_WIDTH - direct_distance
            # Use the shorter of the two possible distances
            current_min_distance = min(direct_distance, current_wrap_distance)

            next_distance = abs(agent_x - next_x)
            next_wrapped_distance = vehicle.BLOCK_WIDTH - next_distance
            next_min_distance = min(next_distance, next_wrapped_distance)
            # Determine if vehicle is approaching the agent
            is_approaching = next_min_distance < current_min_distance

            #if distances <= 2:
            #    is_approaching = True
            #if vehicle.direction == 'right':
            #    if next_x > current_x:  # Normal movement
            #        if agent_x < current_x and agent_x < next_x:
            #            is_approaching = True
            #        is_approaching = (current_x < agent_x < next_x)
            #    else:  # Wraparound case
            #        is_approaching = (agent_x > current_x or agent_x < next_x)
            #        # Special case: vehicle near right edge, agent near left
            #        if current_x >= vehicle.BLOCK_WIDTH - 2 and agent_x <= 1:
            #            is_approaching = True
            #            distance = wrap_distance
            #
            #else:  # Moving left
            #    if next_x < current_x:  # Normal movement
            #        is_approaching = (next_x < agent_x < current_x)
            #    else:  # Wraparound case
            #        is_approaching = (agent_x < current_x or agent_x > next_x)
            #        # Special case: vehicle near left edge, agent near right
            #        if current_x <= 1 and agent_x >= vehicle.BLOCK_WIDTH - 2:
            #            is_approaching = True
            #            distance = wrap_distance
            distances.append((current_min_distance, is_approaching))
        return distances if distances else [(0, False)]