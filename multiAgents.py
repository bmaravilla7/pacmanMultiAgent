# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        score = successorGameState.getScore()
        foodList = newFood.asList()
        if len(foodList) > 0:
            minFoodDistance = min([manhattanDistance(newPos, food) for food in foodList])
            score += 10.0 / minFoodDistance
            score -= 2.0 * len(foodList)
        for ghostState in newGhostStates:
            ghostPos = ghostState.getPosition()
            ghostDistance = manhattanDistance(newPos, ghostPos)
            if ghostDistance > 0:
                if ghostState.scaredTimer > 0:
                    score += 10.0 / ghostDistance
                else:
                    score -= 10.0 / ghostDistance
        return score
        


def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()
        def minimax(agentIndex, depth, gameState):
            if gameState.isWin() or gameState.isLose() or depth == self.depth:
                return self.evaluationFunction(gameState)
            
            actions = gameState.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(gameState)
            if agentIndex == 0:
                bestVal = float("-inf")
                for action in actions:
                    succ = gameState.generateSuccessor(agentIndex, action)
                    bestVal = max(bestVal, minimax(1, depth, succ))
                return bestVal
            else:
                bestVal = float("inf")
                nextAgent = agentIndex + 1

                for action in actions:
                    succ = gameState.generateSuccessor(agentIndex, action)
                    if nextAgent == numAgents:
                        bestVal = min(bestVal, minimax(0, depth + 1, succ))
                    else:
                        bestVal = min(bestVal, minimax(nextAgent, depth, succ))
                return bestVal
        bestAction = None
        bestVal = float("-inf")
        for action in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, action)
            score = minimax(1, 0, succ)
            if score > bestVal:
                bestVal = score
                bestAction = action
        return bestAction

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()

        def alphabeta(agentIndex, depth, gameState, alpha, beta):
            if gameState.isWin() or gameState.isLose() or depth == self.depth:
                return self.evaluationFunction(gameState)
            
            actions = gameState.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(gameState)
            if agentIndex == 0:
                bestVal = float("-inf")
                for action in actions:
                    succ = gameState.generateSuccessor(agentIndex, action)
                    bestVal = max(bestVal, alphabeta(1, depth, succ, alpha, beta))
                    if bestVal > beta:
                        return bestVal
                    alpha = max(alpha, bestVal)
                return bestVal
            else:
                bestVal = float("inf")
                nextAgent = agentIndex + 1

                for action in actions:
                    succ = gameState.generateSuccessor(agentIndex, action)
                    if nextAgent == numAgents:
                        childVal = alphabeta(0, depth + 1, succ, alpha, beta)
                    else:
                        childVal = alphabeta(nextAgent, depth, succ, alpha, beta)
                    bestVal = min(bestVal, childVal)
                    if bestVal < alpha:
                        return bestVal
                    beta = min(beta, bestVal)
                return bestVal
            
        bestAction = None
        bestVal = float("-inf")
        alpha = float("-inf")
        beta = float("inf")
        for action in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, action)
            score = alphabeta(1, 0, succ, alpha, beta)
            if score > bestVal:
                bestVal = score
                bestAction = action
            alpha = max(alpha, bestVal)
        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()
        def expectimax(state, agentIndex, depth):
            if state.isWin() or state.isLose() or depth == self.depth:
                return self.evaluationFunction(state)
            
            actions = state.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(state)
            nextAgent = agentIndex + 1
            
            if nextAgent == numAgents:
                nextAgent = 0
                nextDepth = depth + 1
            else:
                nextDepth = depth
            if agentIndex == 0:
                bestVal = float("-inf")
                for action in actions:
                    succ = state.generateSuccessor(agentIndex, action)
                    bestVal = max(bestVal, expectimax(succ, nextAgent, nextDepth))
                return bestVal
            total = 0.0
            for action in actions:
                succ = state.generateSuccessor(agentIndex, action)
                total += expectimax(succ, nextAgent,nextDepth)
            return total / len(actions)
        bestAction = None
        bestVal = float("-inf")
        for action in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, action)
            score = expectimax(succ, 1, 0)
            if score > bestVal:
                bestVal = score
                bestAction = action
        return bestAction
        

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: The evaluation function considers the following factors: The current score of the game state.
    The distance to the nearest food pellet, which encourages Pacman to eat food.
    The number of remaining food pellets, which encourages Pacman to eat more food.
    The distance to the nearest ghost, which encourages Pacman to avoid ghosts.
    Whether the ghosts are scared, which encourages Pacman to chase scared ghosts.   
    """
    "*** YOUR CODE HERE ***"
    pos = currentGameState.getPacmanPosition()
    food = currentGameState.getFood()
    ghostStates = currentGameState.getGhostStates()
    scaredTimes = [ghostState.scaredTimer for ghostState in ghostStates]
    score = currentGameState.getScore()
    foodList = food.asList()
    pelletList = currentGameState.getCapsules()

    #ghost safety
    minGhostDistance = 999
    minActiveDistance = float("inf")
    for ghost in ghostStates:
        ghostPos = ghost.getPosition()
        distance = manhattanDistance(pos, ghostPos)

        if ghost.scaredTimer == 0:
            minActiveDistance = min(minActiveDistance, distance)    

            if distance <= 1:
                score -= 1000
            if distance == 2:
                score -= 500
            elif distance == 3:
                score -= 300
            else:
                score -= 2.0 / (distance + 1.0)
    #food proximity we want to reward fewerer food and closer food
    score -= 10.0 * len(foodList)
    near_1 = 0
    near_2 = 0
    near_3 = 0
    for f in foodList:
        distance = manhattanDistance(pos, f)
        if distance <= 1:
            near_1 += 1
        elif distance == 2:
            near_2 += 1
        elif distance == 3:
            near_3 += 1
    score += 20 * near_1
    score += 10 * near_2
    score += 5 * near_3


    
    #power pelllets 
    score -= 20 * len(pelletList)
    if pelletList:
        minDistance = min([manhattanDistance(pos, pellet) for pellet in pelletList])
        if minActiveDistance <= 4:
            score += 20.0 / (minDistance + .0)
        else:
            score += 5.0 / (minDistance + 1.0)
    
    return score

# Abbreviation
better = betterEvaluationFunction
