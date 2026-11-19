%% seRNN vs L1: the paper's statistics, on the authors' networks and on mine.
% The paper (Fig. 3) compares modularity and small-worldness of networks with at least
% 90% validation accuracy after 9 epochs, with "a two-sample t-test" and Cohen's d.
% The authors' code (figure_replication_code.m) instead runs ttest, a paired test, on
% L1 and seRNN networks padded into two columns, which pairs unrelated networks.
% Part 1 reproduces their numbers their way, then repeats the test as a two-sample test.
% Part 2 runs the two-sample test on my networks and on their twins.

%% Where things are: change these if your folders are elsewhere
capsule_path = fullfile(getenv('HOME'), 'seRNN-capsule');   % the authors' CodeOcean capsule, unzipped
my_folder = fullfile(getenv('HOME'), 'seRNN-runs-notebook');  % my networks (train_networks.py --strengths notebook)

addpath(genpath(fullfile(capsule_path, 'data', 'prerequisites')));   % Brain Connectivity Toolbox, computeCohen_d
if ~exist('network_data', 'var')   % load the authors' networks if they aren't loaded yet (~1 min)
    load(fullfile(capsule_path, 'data', 'derivatives', 'network_data.mat'));
end

t = 10;          % time point after 9 epochs (1 = before training), as in the paper
accthr = 0.9;    % the paper's threshold for "learned the task"
nperm = 1000;    % random comparison networks for small-worldness, as in the paper
rng(1);
labels = {'corr(w,d)', 'modularity', 'small-worldness'};   % stored measures 2, 3, 4
groups = {'l1', 'seRNN'};   % the authors' names for the two groups

%% Part 1: all of the authors' networks
% Same selection as their code: networks 2-1001, accuracy at least 90% at time point 10.
fprintf('\nPart 1: the authors'' networks (all of them)\n');
fprintf('%16s %6s %6s %12s %12s %8s\n', 'measure', 'n L1', 'n seRNN', 'P (paired)', 'P (2-sample)', 'd');
for k = 3:4
    v = cell(1, 2);
    for g = 1:2
        stats = network_data.trained_rnns.(groups{g}).topology.statistics(2:end, :, :);
        acc = network_data.accuracy.accuracy{g}(2:end, :, 2);
        x = stats(:, t, k);
        v{g} = x(acc(:, t) >= accthr);
    end
    padded = nan(1000, 2);                      % the authors' way: pad into two columns ...
    padded(1:numel(v{1}), 1) = v{1};
    padded(1:numel(v{2}), 2) = v{2};
    [~, p_paired] = ttest(padded(:, 1), padded(:, 2));   % ... and run a paired test
    d = computeCohen_d(padded(:, 1), padded(:, 2));      % their effect size, same call
    [~, p_two] = ttest2(v{1}, v{2});                     % the test the paper describes
    fprintf('%16s %6d %6d %12.3g %12.3g %8.2f\n', labels{k-1}, numel(v{1}), numel(v{2}), p_paired, p_two, abs(d));
end
fprintf('Paper (Fig. 3): modularity P = 2.24e-82, d = 1.07; small-worldness P = 2.82e-19, d = 0.59\n');

%% Part 2: my networks and their twins, two-sample tests
D = network_data.trained_rnns.space.euclidean;
my_names = {'L1', 'seRNN'};
mine = cell(1, 2); theirs = cell(1, 2);
for g = 1:2
    files = dir(fullfile(my_folder, [my_names{g} '_*.mat']));
    stored = network_data.trained_rnns.(groups{g}).topology.statistics;
    stored_acc = network_data.accuracy.accuracy{g};
    m = []; th = [];
    for f = 1:numel(files)
        S = load(fullfile(my_folder, files(f).name));
        i = double(S.network);
        if S.accuracy(t, 2) >= accthr
            n = abs(double(squeeze(S.w_rec(t, :, :))));
            % the measures, with the authors' own lines of code (computing_topology.m)
            r = corr(D(n>0), n(n>0));
            [~, q] = modularity_und(n);
            a = threshold_proportional(n, 0.1); a = double(a > 0);
            e = nnz(a)/2;
            clu_perm = zeros(1, nperm); cpl_perm = zeros(1, nperm);
            for j = 1:nperm
                Arand = makerandCIJ_und(100, e);
                clu_perm(j) = mean(clustering_coef_bu(Arand));
                cpl_perm(j) = charpath(Arand);
            end
            smw = (mean(clustering_coef_bu(a))/mean(clu_perm)) / (charpath(a)/mean(cpl_perm));
            m(end+1, :) = [r q smw]; %#ok<AGROW>
        end
        if stored_acc(i, t, 2) >= accthr
            th(end+1, :) = squeeze(stored(i, t, 2:4))'; %#ok<AGROW>
        end
    end
    mine{g} = m; theirs{g} = th;
end

fprintf('\nPart 2: seRNN vs L1, two-sample t-test, networks with accuracy >= %.0f%% after 9 epochs\n', 100*accthr);
fprintf('%22s %6s %6s %9s %9s %10s %7s\n', '', 'n L1', 'n seRNN', 'mean L1', 'mean seRNN', 'P', 'd');
sets = {mine, theirs}; set_names = {'mine', 'their twins'};
for s = 1:2
    for k = 1:3
        x = sets{s}{1}(:, k); y = sets{s}{2}(:, k);
        [~, p] = ttest2(x, y);
        d = computeCohen_d(y, x);   % positive when seRNN is higher
        fprintf('%22s %6d %6d %9.3f %9.3f %10.3g %7.2f\n', [set_names{s} ', ' labels{k}], numel(x), numel(y), mean(x), mean(y), p, d);
    end
end
