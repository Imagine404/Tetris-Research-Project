# Features

# Feature Ideas 
# Aggregate Height - the sum of all column heights - Why? taller stakcns mean closer to loss
# Holes - empty cells that are filled above - Why? these areas cannot be accessed
# Bumpiness - sum of difference in heights between neighbors - why? a bumpy playing field leaves less opportunity for clean solutions
# Max Height - Tallest Column Why? this ends the game.
# Right Column - height of the rightmost column. Why? keeping it empty leaves a well for an I piece to clear 4 rows (a Tetris)

import numpy as np
 

# number of features
num_features = 5
WELL_MIN_DEPTH = 2
USE_WELL_BUMPINESS = False

# function that returns the height of each column on the board
def column_heights(board):
    rows, cols = board.shape
    heights = []
    for c in range(cols):
        height = 0
        for r in range(rows):
            if board[r,c] == 1:
                height = (rows - r)
                break
        heights.append(height)
    return heights




# features that adds together the height of all of the columns
# the higher this value the closer to the end of the game in some cases
def aggregate_height(heights):
    total = 0
    for i in range(len(heights)):
        total += heights[i]
        agg_height = total
    return agg_height


# feature to detect holes in columns on the game board 
def holes(board):
    count = 0 
    rows, cols = board.shape
    for c in range(cols):
        seen_block = False
        for r in range(rows):
            position = board[r,c]
            if position == 1:
                seen_block = True
            elif seen_block:
                    count += 1
    return count

#  sum of difference in heights between neighbors
'''
def bumpiness(heights):
    bump = 0
    for i in range(len(heights) - 1):
        difference = abs(heights[i] - heights[i +1])
        bump += difference
    return bump
'''
# ^ NEW BUMPINESS FUNCTION TO TAKE IN ACCOUNT THE FOCUS ON TETRISES

def bumpiness(heights):
    bump = 0
    last = len(heights) - 2
    for i in range(len(heights) -1):
        is_well = heights[i] - heights[i +1] >= WELL_MIN_DEPTH
        if USE_WELL_BUMPINESS and i == last and is_well:
            continue
        difference = abs(heights[i] - heights[i +1])
        bump += difference
    return bump

# feature that returns the tallest column
def max_height(heights):
    tallest = heights[0]
    for h in heights:
        if h > tallest:
            tallest = h
    return tallest

# Right side of board feature 
# Idea - we want to prioritize placing pieces on the left side of the board 
# and keep one column on the right open so we can maximize pieces removed at once
def right_column(heights):
    return heights[-1]


# Count the rows a vertical I could complete in the rightmost column.
def tetrisReadyRows(board):
    heights = column_heights(board)
    rightColumnHeight = heights[-1]
    numRows = board.shape[0]

    # The bottom of the I piece lands just above the right column's stack.
    bottomRow = numRows - rightColumnHeight - 1
    topRow = max(0, bottomRow - 3)

    readyRows = 0
    for row in range(topRow, bottomRow + 1):
        cellsLeftOfWell = board[row, :-1]
        if np.all(cellsLeftOfWell == 1):
            readyRows += 1

    return readyRows


# Measure how far the right column sits below its neighbor. - upgraded version of right_column
def rightWellDepth(heights):
    rightColumnHeight = heights[-1]
    neighborHeight = heights[-2]
    wellDepth = neighborHeight - rightColumnHeight

    if wellDepth <= 0:
        return 0

    # A vertical I piece fills up to four cells.
    return min(wellDepth, 4)


# Count how many rows the tallest column extends above the safe height
# if too far above safe height, should stop waiting for I and work to reduce height 
def upperStackHeight(heights, safeHeight=12):
    tallestColumnHeight = max_height(heights)
    if tallestColumnHeight <= safeHeight:
        return 0
    
    return tallestColumnHeight - safeHeight


# function that returns all of our features as a array.
def board_features(board):
    heights = column_heights(board)
    agg_height = aggregate_height(heights)
    m_height = max_height(heights)
    bump = bumpiness(heights)
    h = holes(board)
    right = right_column(heights)
    return np.array([agg_height, h, bump, m_height, right], dtype=np.float32)



if __name__ == "__main__":

    # Test board 
    
    board = np.zeros((20,10), dtype=int)
    board[19, 0:4] = 1
    board[18, 1] = 1
    board[17, 1] = 1
    board[16, 5] = 1
    heights = column_heights(board)
    #print(column_heights(board))
    #print(aggregate_height(heights))
    #print(max_height(heights))
    #print(bumpiness(heights))
    #print(holes(board))
    print(board)
    print(board_features(board))
    # Bumpiness / right column tests
    flat = np.zeros((20, 10), dtype=int)
    flat[16:, :] = 1                  # all columns height 4
    well = np.zeros((20, 10), dtype=int)
    well[16:, :9] = 1                 # column 9 empty: depth 4 well
    dip = np.zeros((20, 10), dtype=int)
    dip[16:, :9] = 1
    dip[17:, 9] = 1                   # column 9 one lower: not a well yet
    up = np.zeros((20, 10), dtype=int)
    up[17:, :9] = 1
    up[14:, 9] = 1                    # column 9 sticks up

    for name, b in [("flat", flat), ("well", well), ("dip", dip), ("up", up)]:
        hts = column_heights(b)
        print(name, "bumpiness:", bumpiness(hts), "right column:", right_column(hts))

