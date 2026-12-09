% --- SIMULATION PHYSIQUE DU PRECOOLER ---
clc; clear; close all;

fprintf('=== SIMULATION PHYSIQUE DU PRECOOLER ===\n');

cycles = 1:200;
efficacite_initiale = 0.95;
taux_encrassement = 0.0016; % <--- La bonne valeur

efficacite = zeros(1, length(cycles));
perte_pression = zeros(1, length(cycles));

for i = 1:length(cycles)
    efficacite(i) = efficacite_initiale * exp(-taux_encrassement * cycles(i));
    perte_pression(i) = 0.05 + (0.01 * (1 - efficacite(i)));
end

seuil_critique = 0.70;
cycle_defaillance = find(efficacite < seuil_critique, 1);

fprintf('Le composant casse physiquement au cycle : %d\n', cycle_defaillance);

% --- SAUVEGARDE FORCÉE ---
nom_fichier = 'physics_precooler_data.csv';
if exist(nom_fichier, 'file')
    delete(nom_fichier); % Supprime l'ancien fichier pour être sûr
end
data = [cycles', efficacite', perte_pression'];
csvwrite(nom_fichier, data);

% Affiche le chemin absolu où le fichier est sauvegardé
fprintf('Fichier sauvegarde dans : %s\n', fullfile(pwd, nom_fichier));

figure;
plot(cycles, efficacite*100, 'b-', 'LineWidth', 2);
hold on;
plot([1 200], [70 70], 'r--', 'LineWidth', 2);
grid on;
