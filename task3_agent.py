import time
import copy
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves
from agents.base_agent import BaseAgent

class Task3Agent(BaseAgent):
    
    def __init__(self, params=None):
        super().__init__()
        default_params = {
            "pawn_val": 90,
            "knight_val": 330,
            "bishop_val": 360,
            "rook_val": 480,
            "queen_val": 860,
            "king_val": 10000,
            "mobility_weight": 5,
            "promotion_bonus": 8700,
            "capture_bonus_scale": 11,
            "center_control_bonus": 61,
            "quiescence_search_depth": 5,
            "time_limit_safety_margin_1": 0.8396810641360682,
            "max_iterative_depth": 6,
            "time_limit": 0.19,
            "time_limit_safety_margin_2": 0.9,
            # "quiescence_search_depth": 4  # Already set above
        }
        if params:
            self.params = {**default_params, **params}
        else:
            self.params = default_params

        self.piece_vals = {
            0: self.params["pawn_val"],
            1: self.params["knight_val"],
            2: self.params["bishop_val"],
            3: self.params["rook_val"],
            4: self.params["queen_val"],
            5: self.params["king_val"]
        }
        self.pawn_table = [
            [0,  0,  0,  0],
            [50, 50, 50, 50],
            [10, 10, 20, 20],
            [5,  5,  10, 10],
            [0,  0,  0,  0]
        ]
        self.knight_table = [
            [-50, -40, -30, -50],
            [-40, -20,  0, -40],
            [-30,  5,  15, -30],
            [-40, -20,  0, -40],
            [-50, -40, -30, -50]
        ]
        self.king_table = [
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-20, -30, -30, -20],
            [20,  20,   0,  20]
        ]
    
    def reset(self):
        pass
    
    def evaluate_position(self, chess_obj):
        score = 0
        for i in range(5):
            for j in range(4):
                piece_info = chess_obj.any_piece_at(i, j)
                if piece_info[0] != -1:
                    piece_type = piece_info[0]
                    piece_color = piece_info[1]
                    val = self.piece_vals[piece_type]
                    positional_bonus = 0
                    if piece_type == 0:
                        if piece_color == 1:
                            positional_bonus = self.pawn_table[i][j]
                        else:
                            positional_bonus = self.pawn_table[4-i][j]
                    elif piece_type == 1:
                        positional_bonus = self.knight_table[i][j]
                    elif piece_type == 5:
                        if piece_color == 1:
                            positional_bonus = self.king_table[i][j]
                        else:
                            positional_bonus = self.king_table[4-i][j]
                    if piece_color == 1:
                        score += val + positional_bonus
                    else:
                        score -= val + positional_bonus
        white_mobility = 0
        black_mobility = 0
        current_turn = chess_obj.turn
        if current_turn == 1:
            piece_matrix, promotion_matrix = chess_obj.legal_moves()
            legal_moves_current = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
            white_mobility = len(legal_moves_current)
        else:
            piece_matrix, promotion_matrix = chess_obj.legal_moves()
            legal_moves_current = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
            black_mobility = len(legal_moves_current)
        score += (white_mobility - black_mobility) * self.params["mobility_weight"]
        return score
    
    def order_moves(self, chess_obj, legal_moves):
        scored_moves = []
        for move in legal_moves:
            (i, j), (dx, dy), promotion = move
            score = 0
            target_i, target_j = i + dx, j + dy
            target_piece = chess_obj.any_piece_at(target_i, target_j)
            if target_piece[0] != -1:
                captured_val = self.piece_vals[target_piece[0]]
                attacker_val = self.piece_vals[chess_obj.piece_at(i, j, chess_obj.turn)]
                score += self.params["capture_bonus_scale"] * captured_val - attacker_val
            if promotion != -1:
                score += self.params["promotion_bonus"]
            if target_i in [1, 2, 3] and target_j in [1, 2]:
                score += self.params["center_control_bonus"]
            scored_moves.append((score, move))
        scored_moves.sort(reverse=True, key=lambda x: x[0])
        return [move for _, move in scored_moves]

    def quiescence_search(self, chess_obj, alpha, beta, maximizing_player, depth):
        stand_pat_score = self.evaluate_position(chess_obj)
        if depth == 0:
            return stand_pat_score
        if maximizing_player:
            if stand_pat_score >= beta:
                return beta
            alpha = max(alpha, stand_pat_score)
        else:
            if stand_pat_score <= alpha:
                return alpha
            beta = min(beta, stand_pat_score)
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        noisy_moves = []
        for move in legal_moves:
            (i, j), (dx, dy), promotion = move
            target_i, target_j = i + dx, j + dy
            if chess_obj.any_piece_at(target_i, target_j)[0] != -1 or promotion != -1:
                noisy_moves.append(move)
        if not noisy_moves:
            return stand_pat_score
        legal_moves = self.order_moves(chess_obj, noisy_moves)
        for move in legal_moves:
            (i, j), (dx, dy), promotion = move
            new_board = copy.deepcopy(chess_obj)
            new_board.make_move(i, j, dx, dy, promotion)
            if maximizing_player:
                eval_score = self.quiescence_search(new_board, alpha, beta, False, depth - 1)
                if eval_score >= beta:
                    return beta
                alpha = max(alpha, eval_score)
            else:
                eval_score = self.quiescence_search(new_board, alpha, beta, True, depth - 1)
                if eval_score <= alpha:
                    return alpha
                beta = min(beta, eval_score)
        return alpha if maximizing_player else beta

    def alpha_beta(self, chess_obj, depth, alpha, beta, maximizing_player):
        game_result = chess_obj.game_result()
        if game_result is not None:
            if game_result == 1:
                return 100000
            elif game_result == -1:
                return -100000
            else:
                return 0
        if depth == 0:
            q_depth = self.params["quiescence_search_depth"]
            return self.quiescence_search(chess_obj, alpha, beta, maximizing_player, q_depth)
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        legal_moves = self.order_moves(chess_obj, legal_moves)
        if len(legal_moves) == 0:
            return 0
        hash_flag = 'EXACT'
        if maximizing_player:
            max_eval = float('-inf')
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                new_board = copy.deepcopy(chess_obj)
                new_board.make_move(i, j, dx, dy, promotion)
                eval_score = self.alpha_beta(new_board, depth - 1, alpha, beta, False)
                max_eval = max(max_eval, eval_score)
                if max_eval >= beta:
                    hash_flag = 'LOWERBOUND'
                    max_eval = beta
                    break
                alpha = max(alpha, max_eval)
            return max_eval
        else:
            min_eval = float('inf')
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                new_board = copy.deepcopy(chess_obj)
                new_board.make_move(i, j, dx, dy, promotion)
                eval_score = self.alpha_beta(new_board, depth - 1, alpha, beta, True)
                min_eval = min(min_eval, eval_score)
                if min_eval <= alpha:
                    hash_flag = 'UPPERBOUND'
                    min_eval = alpha
                    break
                beta = min(beta, min_eval)
            return min_eval
    
    def move(self, chess_obj):
        start_time = time.time()
        time_limit = self.params["time_limit"]
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        if len(legal_moves) == 0:
            return None
        legal_moves = self.order_moves(chess_obj, legal_moves)
        maximizing = (chess_obj.turn == 1)
        best_move = legal_moves[0]
        for depth in range(1, self.params["max_iterative_depth"] + 1):
            if time.time() - start_time > time_limit * self.params["time_limit_safety_margin_1"]:
                break
            current_best = None
            best_val = float('-inf') if maximizing else float('inf')
            for move in legal_moves:
                if time.time() - start_time > time_limit * self.params["time_limit_safety_margin_2"]:
                    break
                (i, j), (dx, dy), promotion = move
                new_board = copy.deepcopy(chess_obj)
                new_board.make_move(i, j, dx, dy, promotion)
                if maximizing:
                    val = self.alpha_beta(new_board, depth - 1, float('-inf'), float('inf'), False)
                    if val > best_val:
                        best_val = val
                        current_best = move
                else:
                    val = self.alpha_beta(new_board, depth - 1, float('-inf'), float('inf'), True)
                    if val < best_val:
                        best_val = val
                        current_best = move
            if time.time() - start_time > time_limit * self.params["time_limit_safety_margin_2"]:
                break
            if current_best is not None:
                best_move = current_best
        (i, j), (dx, dy), promotion = best_move
        chess_obj.make_move(i, j, dx, dy, promotion)
        return best_move
