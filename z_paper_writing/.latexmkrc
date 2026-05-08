$out_dir = 'out';
$aux_dir = 'out';
$pdf_mode = 1;

# Use bibtex through latexmk so citations resolve in one build chain.
$bibtex = 'bibtex %O %B';

# Keep generated files out of the project root.
$emulate_aux = 1;
