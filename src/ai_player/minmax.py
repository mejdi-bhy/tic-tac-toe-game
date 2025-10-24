import random
from copy import deepcopy
from typing import Tuple, Dict

class TicTacToeAI:
    """
    TicTacToe AI with three difficulty levels:
      - Easy: random moves
      - Medium: tries to win or block, else random
      - Hard: Minimax + Alpha-Beta pruning (perfect play)

    Features:
      - Choose who starts first (AI or player)
      - Track wins/draws per player
      - Auto-reset board after each game
      - Stop match at target number of wins, then reset
    """

    def __init__(self, first_player="player", max_wins=3, level="hard"):
        self.first_player = first_player.lower()
        self.max_wins = max_wins
        self.level = level.lower()

        self.AI = 'X'
        self.HUMAN = 'O'

        self.board = [[' ' for _ in range(3)] for _ in range(3)]
        self.scores = {'AI': 0, 'draws': 0}
        self.game_count = 0
        self.current_player_id = None

        self.first_ai_move = None
        if self.first_player == "ai":
            self.first_ai_move = self._find_best_move()

    def _is_moves_left(self):
        return any(cell == ' ' for row in self.board for cell in row)

    def _check_winner(self, player):
        for i in range(3):
            if all(self.board[i][j] == player for j in range(3)):
                return True
            if all(self.board[j][i] == player for j in range(3)):
                return True
        if all(self.board[i][i] == player for i in range(3)):
            return True
        if all(self.board[i][2 - i] == player for i in range(3)):
            return True
        return False

    def _evaluate(self, depth):
        if self._check_winner(self.AI):
            return 10 - depth
        if self._check_winner(self.HUMAN):
            return -10 + depth
        return 0

    def _minimax(self, depth, alpha, beta, is_max):
        score = self._evaluate(depth)
        if score != 0:
            return score
        if not self._is_moves_left():
            return 0

        if is_max:
            best = -float('inf')
            for i in range(3):
                for j in range(3):
                    if self.board[i][j] == ' ':
                        self.board[i][j] = self.AI
                        best = max(best, self._minimax(depth + 1, alpha, beta, False))
                        self.board[i][j] = ' '
                        alpha = max(alpha, best)
                        if beta <= alpha:
                            break
            return best
        else:
            best = float('inf')
            for i in range(3):
                for j in range(3):
                    if self.board[i][j] == ' ':
                        self.board[i][j] = self.HUMAN
                        best = min(best, self._minimax(depth + 1, alpha, beta, True))
                        self.board[i][j] = ' '
                        beta = min(beta, best)
                        if beta <= alpha:
                            break
            return best

    def _find_best_move(self):
        best_val = -float('inf')
        best_move = (-1, -1)
        for i in range(3):
            for j in range(3):
                if self.board[i][j] == ' ':
                    self.board[i][j] = self.AI
                    move_val = self._minimax(0, -float('inf'), float('inf'), False)
                    self.board[i][j] = ' '
                    if move_val > best_val:
                        best_move = (i, j)
                        best_val = move_val
        return best_move

    def _ai_move(self):
        """Decide and play AI move according to difficulty level."""
        available = [(i, j) for i in range(3) for j in range(3) if self.board[i][j] == ' ']
        if not available:
            return (-1, -1)

        if self.level == "easy":
            move = random.choice(available)

        elif self.level == "medium":
            move = None

            for (i, j) in available:
                self.board[i][j] = self.AI
                if self._check_winner(self.AI):
                    move = (i, j)
                    self.board[i][j] = ' '
                    break
                self.board[i][j] = ' '

            if not move:
                for (i, j) in available:
                    self.board[i][j] = self.HUMAN
                    if self._check_winner(self.HUMAN):
                        move = (i, j)
                        self.board[i][j] = ' '
                        break
                    self.board[i][j] = ' '

            if not move:
                move = random.choice(available)

        else:
            move = self._find_best_move()

        i, j = move
        if i != -1:
            self.board[i][j] = self.AI
        return (i, j)

    def _reset_board(self):
        self.board = [[' ' for _ in range(3)] for _ in range(3)]

    def _maybe_reset_match(self):
        """Reset scores if someone reaches max_wins."""
        if self.scores['AI'] >= self.max_wins or any(
            self.scores.get(k, 0) >= self.max_wins for k in self.scores if k not in ('AI', 'draws')
        ):
            self.scores = {'AI': 0, 'draws': 0}
            self.game_count = 0
            self.first_ai_move = None

    def make_player_move(self, player_id: str, i: int, j: int) -> Tuple[int, int, Dict[str, int], int]:
        if not (0 <= i < 3 and 0 <= j < 3):
            raise ValueError("Move coordinates must be between 0 and 2.")
        if self.board[i][j] != ' ':
            raise ValueError("Invalid move: cell already taken.")

        if player_id not in self.scores:
            self.scores[player_id] = 0
        self.current_player_id = player_id

        self.board[i][j] = self.HUMAN

        if self._check_winner(self.HUMAN):
            self.scores[player_id] += 1
            self.game_count += 1
            self._reset_board()
            return (-1, -1, deepcopy(self.scores), self.game_count)

        if not self._is_moves_left():
            self.scores['draws'] += 1
            self.game_count += 1
            self._reset_board()
            return (-1, -1, deepcopy(self.scores), self.game_count)

        ai_i, ai_j = self._ai_move()

        if self._check_winner(self.AI):
            self.scores['AI'] += 1
            self.game_count += 1
            self._reset_board()
            return (ai_i, ai_j, deepcopy(self.scores), self.game_count)

        if not self._is_moves_left():
            self.scores['draws'] += 1
            self.game_count += 1
            self._reset_board()
            return (ai_i, ai_j, deepcopy(self.scores), self.game_count)

        return (ai_i, ai_j, deepcopy(self.scores), self.game_count)

    def get_first_ai_move(self):
        """Return AI's first move if it started the game."""
        return self.first_ai_move

    def get_scores(self):
        """Return current match scores."""
        return deepcopy(self.scores)
