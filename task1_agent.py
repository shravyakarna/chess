import random
from typing import Tuple, List
from agents.base_agent import BaseAgent
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task1Agent(BaseAgent):
    
    def __init__(self):
        super().__init__()
        self.piece_values = {
            0: 100,
            1: 320,
            2: 330,
            3: 500,
            4: 900,
            5: 20000
        }
        
        self.pawn_table = [
            [0, 0, 0, 0],
            [50, 50, 50, 50],
            [10, 10, 20, 20],
            [5, 5, 10, 10],
            [0, 0, 0, 0]
        ]
        
        self.knight_table = [
            [-50, -40, -30, -50],
            [-40, -20, 0, -40],
            [-30, 5, 10, -30],
            [-40, -20, 0, -40],
            [-50, -40, -30, -50]
        ]
        
        self.king_table = [
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-30, -40, -40, -30],
            [-20, -30, -30, -20],
            [20, 20, 0, 20]
        ]
    
    def reset(self):
        """Reset agent state between games"""
        pass
    
    def evaluate_board(self, chess_obj) -> float:
        
        score = 0
        
        result = chess_obj.game_result()
        if result is not None:
            if result == 1:
                return 100000
            elif result == -1:
                return -100000
            else:
                return 0
        
        for i in range(5):
            for j in range(4):
                piece_info = chess_obj.any_piece_at(i, j)
                if piece_info[0] != -1:
                    piece_type, color = piece_info
                    piece_value = self.piece_values[piece_type]
                    
                    pos_bonus = 0
                    if piece_type == 0:
                        if color == 1:
                            pos_bonus = self.pawn_table[i][j]
                        else:
                            pos_bonus = self.pawn_table[4 - i][j]
                    elif piece_type == 1:
                        if color == 1:
                            pos_bonus = self.knight_table[i][j]
                        else:
                            pos_bonus = self.knight_table[4 - i][j]
                    elif piece_type == 5:
                        if color == 1:
                            pos_bonus = self.king_table[i][j]
                        else:
                            pos_bonus = self.king_table[4 - i][j]
                    
                    if color == 1:
                        score += piece_value + pos_bonus
                    else:
                        score -= piece_value + pos_bonus
        
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        mobility_bonus = len(legal_moves) * 10
        
        if chess_obj.turn == 1:
            score += mobility_bonus
        else:
            score -= mobility_bonus
        
        return score
    
    def minimax(self, chess_obj, depth: int, alpha: float, beta: float, 
                maximizing: bool) -> Tuple[float, object]:
        
        if depth == 0 or not chess_obj.has_legal_moves:
            return self.evaluate_board(chess_obj), None
        
        piece_matrix, promotion_matrix = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
        
        if not legal_moves:
            return self.evaluate_board(chess_obj), None
        
        best_move = None
        
        if maximizing:
            max_eval = float('-inf')
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                
                child = chess_obj.copy()
                child.make_move(i, j, dx, dy, promotion)
                
                eval_score, _ = self.minimax(child, depth - 1, alpha, beta, False)
                
                if eval_score > max_eval or (eval_score == max_eval and random.random() < 0.5):
                    max_eval = eval_score
                    best_move = move
                
                alpha = max(alpha, eval_score)
                if beta <= alpha:
                    break
            
            return max_eval, best_move
        else:
            min_eval = float('inf')
            for move in legal_moves:
                (i, j), (dx, dy), promotion = move
                
                child = chess_obj.copy()
                child.make_move(i, j, dx, dy, promotion)
                
                eval_score, _ = self.minimax(child, depth - 1, alpha, beta, True)
                
                if eval_score < min_eval or (eval_score == min_eval and random.random() < 0.5):
                    min_eval = eval_score
                    best_move = move
                
                beta = min(beta, eval_score)
                if beta <= alpha:
                    break
            
            return min_eval, best_move
    
    def move(self, chess_obj):
        
        maximizing = (chess_obj.turn == 1)
        
        _, best_move = self.minimax(chess_obj, 2, float('-inf'), float('inf'), maximizing)
        
        if best_move is None:
            piece_matrix, promotion_matrix = chess_obj.legal_moves()
            legal_moves = piece_matrix_to_legal_moves(piece_matrix, promotion_matrix)
            if legal_moves:
                best_move = random.choice(legal_moves)
        
        return best_move
