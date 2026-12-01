/**
 * Builds the SFX rating Google Form from q001.jpg ... q040.jpg in a Drive folder.
 *
 * 1. Upload the 40 qNNN.jpg images to a Google Drive folder.
 * 2. Paste that folder's ID below (the part after /folders/ in its URL).
 * 3. Run buildForm() and approve the permissions prompt.
 * 4. Open View > Logs (or Execution log) for the edit link, the link to send out,
 *    and the responses spreadsheet.
 */

const FOLDER_ID = 'PASTE_FOLDER_ID_HERE';
const FORM_TITLE = 'Manga sound-effect translation: rating study';

const DESCRIPTION =
  'For each image: LEFT is the original Japanese manga panel, RIGHT is an automatic ' +
  'translation of the sound effect into English (the intended word is printed below).\n\n' +
  'Rate 1 (worst) to 5 (best):\n' +
  '1. Style: how well does the English lettering match the look of the original Japanese ' +
  'sound effect (stroke shape, thickness, texture, energy)?\n' +
  '2. Residual: how free is the result of leftover Japanese strokes or other artifacts? ' +
  '(1 = lots of leftovers, 5 = none)\n' +
  '3. Readability: how easily can you read the English text?';

const ROWS = ['Style', 'Residual', 'Readability'];
const COLS = ['1', '2', '3', '4', '5'];
const REMINDER =
  '1 = worst, 5 = best. Style: matches the original lettering. ' +
  'Residual: no leftover Japanese strokes (5 = none). Readability: easy to read.';

function buildForm() {
  // Collect qNNN.jpg files and sort them by their number.
  const files = [];
  const it = DriveApp.getFolderById(FOLDER_ID).getFiles();
  while (it.hasNext()) {
    const f = it.next();
    const m = f.getName().match(/^q(\d+)\.jpe?g$/i);
    if (m) files.push({ file: f, n: parseInt(m[1], 10) });
  }
  if (files.length === 0) throw new Error('No qNNN.jpg files found in that folder.');
  files.sort((a, b) => a.n - b.n);

  const form = FormApp.create(FORM_TITLE)
    .setDescription(DESCRIPTION)
    .setProgressBar(true)
    .setCollectEmail(false);

  files.forEach(({ file, n }, i) => {
    // One image per page so raters don't scroll through 40 panels at once.
    if (i > 0) form.addPageBreakItem().setTitle(`Image ${i + 1} of ${files.length}`);

    form.addImageItem()
      .setTitle(`Image ${n}`)
      .setImage(file.getBlob())
      .setWidth(740)
      .setAlignment(FormApp.Alignment.CENTER);

    // Title "Q<n>" makes the response columns "Q1 [Style]", "Q1 [Residual]", ...
    // which line up with the question column in key.csv.
    form.addGridItem()
      .setTitle(`Q${n}`)
      .setHelpText(REMINDER)
      .setRows(ROWS)
      .setColumns(COLS)
      .setRequired(true);
  });

  // Send responses to a new spreadsheet.
  const sheet = SpreadsheetApp.create(FORM_TITLE + ' (responses)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());

  Logger.log('Edit the form:   ' + form.getEditUrl());
  Logger.log('Send to raters:  ' + form.getPublishedUrl());
  Logger.log('Responses sheet: ' + sheet.getUrl());
}
