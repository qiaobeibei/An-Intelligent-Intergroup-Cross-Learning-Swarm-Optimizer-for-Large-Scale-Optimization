% Intelligent Intergroup Cross-Learning Swarm Optimizer
% Corresponding Paper: ICLSO：An Intelligent Intergroup Cross-Learning Swarm Optimizer for Large-Scale Optimization
% Author: LEO Qian
% Copyright Notice: This code is for academic exchange only. Any modification, distribution, or commercial use based on this code requires the author's authorization.
% Unauthorized misappropriation, tampering, or commercial use will result in legal liability.

function y1 = ICLSO(n, maxgen, sizepop, Max, Index_fitness)
% Function Purpose: Implement the ICLSO algorithm to solve large-scale optimization problems
% Input Parameters:
%   n               - Dimension of the optimization problem (number of decision variables)
%   maxgen          - Maximum number of iterations for the algorithm
%   sizepop         - Population size (must be a multiple of 6 to support intergroup division)
%   Max             - Upper bound of the decision variable values
%   Index_fitness   - Index of the fitness function (used to select different test functions)
% Output Parameter:
%   y1              - Optimal fitness value obtained at the end of the algorithm iteration

%% 1. Algorithm Parameter Initialization
Dim = n;                  % Assign problem dimension
fai = 0.01;               % Domain control parameter
c1 = 1.8;                 % First learning factor (guides learning from excellent individuals)
c2 = 1.8;                 % Second learning factor (guides learning from population trends)
popmax = Max;             % Upper boundary for population positions
popmin = -Max;            % Lower boundary for population positions
Vmax = 2 * Max;           % Upper boundary for particle velocities
Vmin = -2 * Max;          % Lower boundary for particle velocities

%% 2. Population and Velocity Initialization
% Winner matrix: Stores indices of winners in each horse-racing group (sizepop/6 groups, 3 winners per group)
Winner = zeros(sizepop/6, 3);
% Initialize each particle's position, velocity, and initial fitness
for i = 1:sizepop
    % Randomly initialize position (uniform distribution within [popmin, popmax])
    pop(i, :) = (popmax - popmin) * rand(1, Dim) + popmin;
    % Randomly initialize velocity (uniform distribution within [Vmin, Vmax])
    V(i, :) = (Vmax - Vmin) * rand(1, Dim) + Vmin;
    % Calculate initial fitness using the specified fitness function
    fitness(i, :) = fitness_standard(pop(i, :), Index_fitness);
end

%% 3. Iterative Optimization Loop
% Record array for optimal fitness in each iteration (renamed from TRO to ICLSO)
record_ICLSO = zeros(maxgen, 1);
for t = 1:maxgen
    % Calculate dynamic inertia weight (balances global exploration and local exploitation)
    x1 = c1 * rand;
    x2 = c2 * rand;
    w = 2 - x1 - fai * x2;
    
    % Generate population index sequence (for grouping particles)
    ORIGINAL = [1:1:sizepop];
    % Calculate population mean position (used for domain control)
    x_mean = sum(pop) / sizepop;
    
    % Process each group (6 particles per group)
    for i = 1:sizepop/6
        % Extract indices of 6 particles in the current group
        Original = ORIGINAL((i-1)*6 + 1 : i*6);
        candidate1 = Original(1:3);  % First subgroup (3 particles)
        candidate2 = Original(4:6);  % Second subgroup (3 particles)
        
        %% 3.1 Subgroup Sorting (Identify Winners, Middle, and Losers)
        % Sort first subgroup by fitness (ascending order: smaller fitness = better performance)
        for j = 1:3
            fitness_candidate(j) = fitness(candidate1(j), :);
        end
        [~, Index] = sort(fitness_candidate);
        Winner1_Index = candidate1(Index(1));  % Winner of subgroup 1
        Middle1_Index = candidate1(Index(2));  % Middle performer of subgroup 1
        Losser1_Index = candidate1(Index(3));  % Loser of subgroup 1
        
        % Sort second subgroup by fitness (ascending order)
        for j = 1:3
            fitness_candidate(j) = fitness(candidate2(j), :);
        end
        [~, Index] = sort(fitness_candidate);
        Winner2_Index = candidate2(Index(1));  % Winner of subgroup 2
        Middle2_Index = candidate2(Index(2));  % Middle performer of subgroup 2
        Losser2_Index = candidate2(Index(3));  % Loser of subgroup 2
        
        %% 3.2 Intergroup Cross-Learning (Tian Ji's Horse-Racing Strategy)
        % Case 1: Loser of subgroup 1 vs Winner of subgroup 2
        if fitness(Losser1_Index) > fitness(Winner2_Index)
            p1 = Losser1_Index;  % Loser to be updated (needs learning)
            p2 = Winner2_Index;  % Learning object (excellent individual)
        else
            p1 = Winner2_Index;
            p2 = Losser1_Index;
        end
        Winner(i, 1) = p2;
        % Update velocity and position of p1
        V(p1, :) = w * V(p1, :) + x1 * (pop(p2, :) - pop(p1, :)) + fai * x2 * (x_mean - pop(p1, :));
        V(p1, find(V(p1, :) > Vmax)) = Vmax;  % Enforce velocity boundary
        V(p1, find(V(p1, :) < Vmin)) = Vmin;
        pop(p1, :) = pop(p1, :) + V(p1, :);    % Update position
        pop(p1, find(pop(p1, :) > popmax)) = popmax;  % Enforce position boundary
        pop(p1, find(pop(p1, :) < popmin)) = popmin;
        fitness(p1) = fitness_standard(pop(p1, :), Index_fitness);  % Update fitness after position change
        
        % Case 2: Middle of subgroup 1 vs Loser of subgroup 2
        if fitness(Middle1_Index, :) > fitness(Losser2_Index, :)
            p1 = Middle1_Index;  % Performer to be updated
            p2 = Losser2_Index;  % Learning object
        else
            p1 = Losser2_Index;
            p2 = Middle1_Index;
        end
        Winner(i, 2) = p2;
        % Update velocity and position of p1
        V(p1, :) = w * V(p1, :) + x1 * (pop(p2, :) - pop(p1, :)) + fai * x2 * (x_mean - pop(p1, :));
        V(p1, find(V(p1, :) > Vmax)) = Vmax;
        V(p1, find(V(p1, :) < Vmin)) = Vmin;
        pop(p1, :) = pop(p1, :) + V(p1, :);
        pop(p1, find(pop(p1, :) > popmax)) = popmax;
        pop(p1, find(pop(p1, :) < popmin)) = popmin;
        fitness(p1) = fitness_standard(pop(p1, :), Index_fitness);
        
        % Case 3: Winner of subgroup 1 vs Middle of subgroup 2
        if fitness(Winner1_Index, :) > fitness(Middle2_Index, :)
            p1 = Winner1_Index;  % Performer to be updated
            p2 = Middle2_Index;  % Learning object
        else
            p1 = Middle2_Index;
            p2 = Winner1_Index;
        end
        Winner(i, 3) = p2;
        % Update velocity and position of p1
        V(p1, :) = w * V(p1, :) + x1 * (pop(p2, :) - pop(p1, :)) + fai * x2 * (x_mean - pop(p1, :));
        V(p1, find(V(p1, :) > Vmax)) = Vmax;
        V(p1, find(V(p1, :) < Vmin)) = Vmin;
        pop(p1, :) = pop(p1, :) + V(p1, :);
        pop(p1, find(pop(p1, :) > popmax)) = popmax;
        pop(p1, find(pop(p1, :) < popmin)) = popmin;
        fitness(p1) = fitness_standard(pop(p1, :), Index_fitness);
        
        %% 3.3 Intragroup Winner Competition Learning
        % Sort the 3 winners of the current group to identify the top performer
        for k = 1:3
            fitness_candidate(k) = fitness(Winner(i, k), :);
        end
        [~, Index2] = sort(fitness_candidate);
        Top_Winner_Index = Winner(i, Index2(1));  % Top winner of the group
        Middle_Winner_Index = Winner(i, Index2(2));  % Middle winner
        Bottom_Winner_Index = Winner(i, Index2(3));  % Bottom winner (needs learning)
        
        % Update Middle Winner (learn from Top Winner)
        j = Middle_Winner_Index;
        V(j, :) = w * V(j, :) + x1 * (pop(Top_Winner_Index, :) - pop(j, :)) + fai * x2 * (x_mean - pop(j, :));
        V(j, find(V(j, :) > Vmax)) = Vmax;
        V(j, find(V(j, :) < Vmin)) = Vmin;
        pop(j, :) = pop(j, :) + V(j, :);
        pop(j, find(pop(j, :) > popmax)) = popmax;
        pop(j, find(pop(j, :) < popmin)) = popmin;
        fitness(j) = fitness_standard(pop(j, :), Index_fitness);
        
        % Update Bottom Winner (learn from both Top and Middle Winners)
        j = Bottom_Winner_Index;
        w = 2 - x1 - x2;  % Adjust inertia weight for stronger exploitation
        V(j, :) = w * V(j, :) + x1 * (pop(Top_Winner_Index, :) - pop(j, :)) + x2 * (pop(Middle_Winner_Index, :) - pop(j, :));
        V(j, find(V(j, :) > Vmax)) = Vmax;
        V(j, find(V(j, :) < Vmin)) = Vmin;
        pop(j, :) = pop(j, :) + V(j, :);
        pop(j, find(pop(j, :) > popmax)) = popmax;
        pop(j, find(pop(j, :) < popmin)) = popmin;
        fitness(j) = fitness_standard(pop(j, :), Index_fitness);
    end
    
    % Record the optimal fitness of the current iteration
    record_ICLSO(t, :) = min(fitness);
end

% Output the optimal fitness at the end of iteration
y1 = record_ICLSO(end);
end