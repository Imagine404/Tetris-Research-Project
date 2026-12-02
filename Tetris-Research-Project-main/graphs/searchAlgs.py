import heapq

"""
Takes in an explicit starting node
EXPLICIT
"""
def bfs (startNode, isEndFunction, limit = None):
    nodesSearched = 1   
    visited = {startNode.key: 0} # Dont want to loop
    neighbors = startNode.neighbors 
    frontierHeap = [] # [(depth, cost, node, path)]
    for neighborArr in neighbors:
        neighbor = neighborArr[0]
        neighborCost = neighborArr[1]
        depth = 1
        path = [startNode, neighbor]
        heapq.heappush(frontierHeap, (depth, neighborCost, neighbor , path))

    while frontierHeap:
        depth, nodeCost, node, path = heapq.heappop(frontierHeap)
        nodesSearched += 1

        if isEndFunction(node):
            return depth, nodeCost, path, nodesSearched
        
        if limit is not None:
            if depth > limit:
                print('EXITED BFS DUE TO DEPTH LIMIT')
                return 0, 0, []
        
        neighbors = node.neighbors 
        for neighborArr in neighbors:
            neighborDepth = depth + 1
            neighbor = neighborArr[0]
            neighborCost = nodeCost + neighborArr[1]
            # If its never been visited && if the cost is lower dont consider it
            if neighbor.key in visited and visited[neighbor.key] <= neighborCost:
                continue

            visited[neighbor.key] = neighborCost
            
            neighborPath = path + [neighbor]
            heapq.heappush(frontierHeap, (neighborDepth, neighborCost, neighbor, neighborPath))


"""
Takes in an explicit starting node
EXPLICIT
"""
def greedy (startNode, isEndFunction, costLimit = None):
    nodesSearched = 1   
    visited = {startNode.key: 0} # Dont want to loop
    neighbors = startNode.neighbors  # [[node,cost],ect]
    frontierHeap = [] # [(depth, node, cost, path)]
    for neighborArr in neighbors:
        neighbor = neighborArr[0]
        neighborCost = neighborArr[1]
        path = [startNode, neighbor]
        heapq.heappush(frontierHeap, (neighborCost, neighbor, path))


    while frontierHeap:
        nodeCost, node, path = heapq.heappop(frontierHeap)
        nodesSearched += 1

        if isEndFunction(node):
            depth = len(path) - 1
            return depth, nodeCost, path, nodesSearched
        
        if costLimit is not None:
            if nodeCost > costLimit:
                print('EXITED ASTAR DUE TO COST LIMIT')
                return 0, 0, []
        
        neighbors = node.neighbors 
        for neighborArr in neighbors:
            neighbor = neighborArr[0]
            neighborCost = nodeCost + neighborArr[1]

            # If its never been visited && if the cost is lower
            if neighbor.key in visited and visited[neighbor.key] <= neighborCost:
                continue

            visited[neighbor.key] = neighborCost
            neighborPath = path + [neighbor]
            heapq.heappush(frontierHeap, (neighborCost, neighbor, neighborPath))


"""
Takes in an implicit starting node
IMPLICIT
"""


###########################
### IMPLICIT FUNCTIONS ####
###########################

"""
    bfsImplicit is almost exactly the same execpt it has to 
"""
def bfsImplicit (startNode, isEndFunction, limit = None):
    visited = {startNode.key: 0} # Dont want to loop
    nodesSearched = 1   
    startNode.discover() # Runs to find the neighbors
    neighbors = startNode.neighbors 
    frontierHeap = [] # [(depth, cost, node, path)]
    for neighborArr in neighbors:
        neighbor = neighborArr[0]
        neighborCost = neighborArr[1]
        depth = 1
        path = [startNode, neighbor]
        heapq.heappush(frontierHeap, (depth, neighborCost, neighbor , path))

    while frontierHeap:
        depth, nodeCost, node, path = heapq.heappop(frontierHeap)

        if isEndFunction(node):
            return depth, nodeCost, path, nodesSearched 
        
        if limit is not None:
            if depth > limit:
                print('EXITED BFS DUE TO DEPTH LIMIT')
                return 0, 0, [], nodesSearched 
        
        node.discover() # Runs to find the neighbors
        nodesSearched += 1
        neighbors = node.neighbors 
        neighborDepth = depth + 1
        for neighborArr in neighbors:
            neighbor = neighborArr[0]
            neighborCost = nodeCost + neighborArr[1]
            # If its never been visited && if the cost is lower
            if neighbor.key in visited and visited[neighbor.key] <= neighborCost:
                continue

            visited[neighbor.key] = neighborCost

            neighborPath = path + [neighbor]
            heapq.heappush(frontierHeap, (neighborDepth, neighborCost, neighbor, neighborPath))
        


"""
Notes on heuristic:
fronteir cost = f(n) = h(n) + g(n)
h(n) = heuristic
g(n) = cost to time
"""
def AStarImplicit (startNode, isEndFunction, huristicFunction, limit = None):
    nodesSearched = 1
    visited = {startNode.key: 0} # Dont want to loop
    startNode.discover() # Runs to find the neighbors
    neighbors = startNode.neighbors 
    frontierHeap = [] # [(depth, cost, node, path)]
    for neighborArr in neighbors:
        neighbor = neighborArr[0]
        gCost = neighborArr[1]
        fCost = gCost + huristicFunction(neighbor)
        depth = 1
        path = [startNode, neighbor]
        heapq.heappush(frontierHeap, (fCost, depth, gCost, neighbor , path))

    while frontierHeap:
        fCost, depth, nodeCost, node, path = heapq.heappop(frontierHeap)

        if isEndFunction(node):
            return depth, nodeCost, path, nodesSearched, True
        
        nodesSearched += 1
        
        if limit is not None:
            if nodesSearched > limit:
                print('EXITED ASTAR DUE TO DEPTH LIMIT')
                return depth, nodeCost, [path[-1]], nodesSearched, False
        
        node.discover() # Runs to find the neighbors
        neighbors = node.neighbors 
        neighborDepth = depth + 1
        for neighborArr in neighbors:
            neighbor = neighborArr[0]
            gCost = nodeCost + neighborArr[1]
            huristic = huristicFunction(neighbor)
            fCost = gCost + huristic

            # If its never been visited && if the cost is lower
            if (visited.get(neighbor.key, False)) and (visited.get(neighbor.key, 0) <= gCost):
                continue

            visited[neighbor.key] = gCost

            neighborPath = path + [neighbor]

            # Add to frontier
            heapq.heappush(frontierHeap, (fCost, neighborDepth, gCost, neighbor, neighborPath))
        



