function save_fig(f, base)
%SAVE_FIG  Simpan figure sebagai PNG dan SVG.
try, saveas(f, [base '.png']); catch, end
try, saveas(f, [base '.svg']); catch, end
end
