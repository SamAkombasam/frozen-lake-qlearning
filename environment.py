class FrozenLakeEnv:

    def __init__(self):

        self.grid = [
            "SFFFFFFF",
            "FFFFFFFF",
            "FFFHFFFF",
            "FFFHFFFF",
            "FFFHFFFF",
            "FHHFFFHF",
            "FHFFHFHF",
            "FFFHFFFG"
        ]

        self.rows = 8
        self.cols = 8

        self.start_position = (0, 0)
        self.current_position = self.start_position

        self.num_states = self.rows * self.cols
        self.num_actions = 4

    def reset(self):

        self.current_position = self.start_position

        return self.get_state()

    def get_state(self):

        row, col = self.current_position

        return row * self.cols + col

    def is_terminal(self):

        row, col = self.current_position

        tile = self.grid[row][col]

        return tile in ["H", "G"]

    def step(self, action):

        row, col = self.current_position

        if action == 0:
            col -= 1

        elif action == 1:
            row += 1

        elif action == 2:
            col += 1

        elif action == 3:
            row -= 1

        row = max(0, min(row, self.rows - 1))
        col = max(0, min(col, self.cols - 1))

        self.current_position = (row, col)

        tile = self.grid[row][col]

        reward = -0.01
        done = False

        if tile == "H":
            reward = -1
            done = True

        elif tile == "G":
            reward = 1
            done = True

        return self.get_state(), reward, done

    def render(self):

        for r in range(self.rows):

            line = ""

            for c in range(self.cols):

                if (r, c) == self.current_position:
                    line += "A "
                else:
                    line += self.grid[r][c] + " "

            print(line)

        print()