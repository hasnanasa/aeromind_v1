% ==========================================
% SIMULATION PHYSIQUE & NON-LINÉAIRE (AEROMIND)
% Validation de la décision de l'IA par graphiques
% ==========================================
clc; clear; close all;

fprintf('=== SIMULATION PHYSIQUE AEROMIND ===\n');
fprintf('Validation de la décision IA sur 3 avions\n\n');

% ==========================================
% 1. PARAMÈTRES PHYSIQUES
% ==========================================
temps = 0:0.1:15; % 0 à 15 heures (pas de 0.1h)

% Les 3 avions avec leurs caractéristiques
avions = {
    struct('nom', 'Avion-A', 'rul_0', 5,  'lambda', 0.20, 'couleur', 'r'),
    struct('nom', 'Avion-B', 'rul_0', 15, 'lambda', 0.08, 'couleur', 'b'),
    struct('nom', 'Avion-C', 'rul_0', 40, 'lambda', 0.02, 'couleur', 'g')
};

% Constantes de coût
BASE_COST = 10000;
CASCADE_COST = 80000;
DOWNTIME_HOUR = 5000;
GAMMA = 0.15; % Inflation
ALPHA = 0.20; % Cascade

% ==========================================
% 2. CALCUL DES COURBES
% ==========================================
figure('Name', 'AEROMIND - Validation Physique', 'Position', [100 100 1400 900]);

% --- Subplot 1 : Dégradation de la RUL ---
subplot(2, 2, 1);
hold on;
for i = 1:length(avions)
    a = avions{i};
    rul = a.rul_0 * exp(-a.lambda * temps);
    plot(temps, rul, a.couleur, 'LineWidth', 2, 'DisplayName', a.nom);
end
yline(0, 'k--', 'LineWidth', 1.5);
xlabel('Temps (heures)');
ylabel('RUL restante (heures)');
title('1. Dégradation Exponentielle de la RUL');
legend('Location', 'northeast');
grid on;
hold off;

% --- Subplot 2 : Coût de réparation (inflation) ---
subplot(2, 2, 2);
cout_reparation = BASE_COST * exp(GAMMA * temps);
plot(temps, cout_reparation, 'm-', 'LineWidth', 2);
xlabel('Temps (heures)');
ylabel('Coût ($)');
title('2. Inflation du Coût de Réparation');
grid on;

% --- Subplot 3 : Probabilité de cascade ---
subplot(2, 2, 3);
prob_cascade = (1 - exp(-ALPHA * temps)) * 100;
plot(temps, prob_cascade, 'k-', 'LineWidth', 2);
xlabel('Temps (heures)');
ylabel('Probabilité (%)');
title('3. Risque de Cascade (Effet Domino)');
grid on;

% --- Subplot 4 : Coût total par avion ---
subplot(2, 2, 4);
hold on;
couts_totaux = zeros(length(avions), length(temps));
for i = 1:length(avions)
    a = avions{i};
    rul = a.rul_0 * exp(-a.lambda * temps);
    
    % Calcul des coûts
    repair = BASE_COST * exp(GAMMA * temps);
    downtime = DOWNTIME_HOUR * temps;
    cascade = (1 - exp(-ALPHA * temps)) * CASCADE_COST;
    
    % Pénalité de crash si RUL <= 5h
    crash_penalty = max(0, 5 - rul) * 500000;
    
    % Coût total
    cout = repair + downtime + cascade + crash_penalty;
    
    % Application : si RUL <= 0, coût infini (affiché comme très grand)
    cout(rul <= 0) = NaN;
    
    couts_totaux(i, :) = cout;
    plot(temps, cout/1000, a.couleur, 'LineWidth', 2, 'DisplayName', a.nom);
end
xlabel('Temps (heures)');
ylabel('Coût total (k$)');
title('4. Courbe de Coût Total (le "moment optimal")');
legend('Location', 'northwest');
grid on;
ylim([0 300]); % Limiter pour lisibilité
hold off;

% ==========================================
% 3. ANALYSE DE LA DÉCISION IA
% ==========================================
fprintf('--- ANALYSE DE LA DÉCISION IA ---\n\n');

% Coût optimal (T+0 pour chaque avion)
cout_optimal = 0;
for i = 1:length(avions)
    a = avions{i};
    cost = BASE_COST + (1 - exp(-ALPHA*0)) * CASCADE_COST;
    cout_optimal = cout_optimal + cost;
    fprintf('%s : Réparation T+0h -> Coût $%.0f\n', a.nom, cost);
end
fprintf('\nCOÛT TOTAL IA : $%.0f\n\n', cout_optimal);

% Coût de la stratégie naïve (C -> B -> A)
fprintf('--- STRATÉGIE NAÏVE (C -> B -> A) ---\n\n');
cout_naif = 0;
t = 0;
order_naif = [3, 2, 1]; % C, B, A
for idx = order_naif
    a = avions{idx};
    rul_at_t = a.rul_0 * exp(-a.lambda * t);
    
    repair = BASE_COST * exp(GAMMA * t);
    downtime = DOWNTIME_HOUR * t;
    cascade = (1 - exp(-ALPHA * t)) * CASCADE_COST;
    crash_penalty = max(0, 5 - rul_at_t) * 500000;
    
    cost = repair + downtime + cascade + crash_penalty;
    cout_naif = cout_naif + cost;
    
    fprintf('%s réparé à T+%.1fh (RUL=%.1fh) -> Coût $%.0f\n', a.nom, t, rul_at_t, cost);
    t = t + 2;
end
fprintf('\nCOÛT TOTAL NAÏF : $%.0f\n\n', cout_naif);
fprintf('>>> ÉCONOMIE IA : $%.0f <<<\n', cout_naif - cout_optimal);

% ==========================================
% 4. SAUVEGARDE POUR PYTHON
% ==========================================
% On exporte la dégradation et les coûts pour validation croisée
data_rul = [temps', (5*exp(-0.2*temps))', (15*exp(-0.08*temps))', (40*exp(-0.02*temps))'];
csvwrite('data/octave_rul_degradation.csv', data_rul);

data_costs = [temps', couts_totaux(1,:)', couts_totaux(2,:)', couts_totaux(3,:)'];
csvwrite('data/octave_costs.csv', data_costs);

fprintf('\n✅ Fichiers CSV générés :\n');
fprintf('   - data/octave_rul_degradation.csv\n');
fprintf('   - data/octave_costs.csv\n');
fprintf('\n=== FIN DE LA SIMULATION ===\n');