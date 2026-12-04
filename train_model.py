

import numpy as np
import tensorflow as tf

from functools import lru_cache

# --------------------------------
# 1. Check game winner
# --------------------------------

WINNING_POSITIONS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6)
]


def get_winner(board):
    for a, b, c in WINNING_POSITIONS:
        if board[a] == board[b] == board[c] != 0:
            return board[a]

    if 0 not in board:
        return 2  # Draw

    return None


# --------------------------------
# 2. Minimax teacher
# --------------------------------

@lru_cache(maxsize=None)
def minimax(board, player):

    winner = get_winner(board)

    if winner == 1:
        return 1

    if winner == -1:
        return -1

    if winner == 2:
        return 0

    scores = []

    for i in range(9):
        if board[i] == 0:
            new_board = list(board)
            new_board[i] = player

            next_player = -player

            score = minimax(
                tuple(new_board),
                next_player
            )

            scores.append(score)

    if player == 1:
        return max(scores)

    return min(scores)


# --------------------------------
# 3. Generate training examples
# --------------------------------

training_examples = []
visited = set()


def generate_data(board, player):

    state = (tuple(board), player)

    if state in visited:
        return

    visited.add(state)

    if get_winner(board) is not None:
        return

    if player == 1:

        best_score = -float("inf")
        best_moves = []

        for i in range(9):

            if board[i] == 0:

                new_board = list(board)
                new_board[i] = 1

                score = minimax(
                    tuple(new_board),
                    -1
                )

                if score > best_score:
                    best_score = score
                    best_moves = [i]

                elif score == best_score:
                    best_moves.append(i)

        # Save all optimal moves
        for move in best_moves:
            training_examples.append(
                (board.copy(), move)
            )

    # Explore all possible next moves
    for i in range(9):

        if board[i] == 0:

            new_board = board.copy()
            new_board[i] = player

            generate_data(new_board, -player)


# --------------------------------
# 4. Data augmentation
# --------------------------------

def augment_data(board, move):

    matrix = np.array(board).reshape(3, 3)
    indices = np.arange(9).reshape(3, 3)

    for reflected in [False, True]:

        b = np.fliplr(matrix) if reflected else matrix
        idx = np.fliplr(indices) if reflected else indices

        for rotation in range(4):

            transformed_board = np.rot90(b, rotation)
            transformed_indices = np.rot90(idx, rotation)

            new_move = np.argwhere(
                transformed_indices == move
            )[0]

            new_move = int(new_move[0] * 3 + new_move[1])

            yield transformed_board.flatten(), new_move


# --------------------------------
# 5. Prepare the dataset
# --------------------------------

print("Generating training data...")

generate_data([0] * 9, 1)

X_data = []
y_data = []

for board, move in training_examples:

    for transformed_board, transformed_move in augment_data(
        board, move
    ):

        X_data.append(transformed_board)
        y_data.append(transformed_move)


X_train = np.array(X_data, dtype=np.float32)
y_train = np.array(y_data, dtype=np.int32)

print("Training examples:", len(X_train))


# --------------------------------
# 6. Create neural network
# --------------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(9,)),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        9,
        activation="softmax"
    )
])


# --------------------------------
# 7. Compile the model
# --------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# --------------------------------
# 8. Train the neural network
# --------------------------------

print("\nNeural network training started...\n")

model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)


# --------------------------------
# 9. Save the trained model
# --------------------------------

model.save("tic_tac_toe_model.keras")

print("\nTraining completed!")
print("Model saved successfully!")
