/* Which Markovinoff this page is. As plain files (GitHub Pages) it is "browser": the analysis runs in the page and
   the video never leaves the computer. The local command serves its own config.js, which says "server". */
export const MODE = "browser";
export const COMMAND = "uvx --from git+https://github.com/andrewboldi/markovinoff markovinoff";
