/**
 * Builds the judge-validation Google Form from t001.jpg ... t050.jpg in a Drive folder.
 *
 * 1. Upload the 50 tNNN.jpg images to a Google Drive folder.
 * 2. Paste that folder's ID below (the part after /folders/ in its URL).
 * 3. Run buildForm() and approve the permissions prompt.
 * 4. Open the Execution log for the edit link, the link to send out, and the responses sheet.
 * 5. When done: in the responses sheet, File > Download > CSV, save it as responses.csv.
 */

const FOLDER_ID = 'PASTE_FOLDER_ID_HERE';
const FORM_TITLE = 'Reading manga sound effects';

const DESCRIPTION =
  'Each image shows the same area twice.\n\n' +
  'A: type the English letters exactly as they are drawn, letter by letter, even if it is ' +
  'not a real word. Count repeated letters carefully (e.g. BOOOM vs BOOM). Do not guess what ' +
  'the word was meant to be. If you cannot read any English letters, type NONE. If there are ' +
  'several separate pieces, type them in reading order separated by spaces.\n\n' +
  'B: the same area with everything around it blanked white. Is any Japanese writing ' +
  '(hiragana, katakana or kanji) still visible?\n\n' +
  'Takes about 20-30 minutes. Please do not discuss the answers with anyone.';

function buildForm() {
  const files = [];
  const it = DriveApp.getFolderById(FOLDER_ID).getFiles();
  while (it.hasNext()) {
    const f = it.next();
    const m = f.getName().match(/^t(\d+)\.jpe?g$/i);
    if (m) files.push({ file: f, n: parseInt(m[1], 10) });
  }
  if (files.length === 0) throw new Error('No tNNN.jpg files found in that folder.');
  files.sort((a, b) => a.n - b.n);

  const form = FormApp.create(FORM_TITLE)
    .setDescription(DESCRIPTION)
    .setProgressBar(true)
    .setCollectEmail(false);
  form.addTextItem().setTitle('Your name or initials').setRequired(true);

  files.forEach(({ file, n }, i) => {
    form.addPageBreakItem().setTitle(`Image ${i + 1} of ${files.length}`);
    form.addImageItem()
      .setTitle(`Image ${n}`)
      .setImage(file.getBlob())
      .setWidth(740)
      .setAlignment(FormApp.Alignment.CENTER);
    // Titles "T<n> letters" / "T<n> Japanese" become the response columns read by
    // analyze_human_check.py.
    form.addTextItem()
      .setTitle(`T${n} letters`)
      .setHelpText('A: the English letters exactly as drawn (NONE if none).')
      .setRequired(true);
    form.addMultipleChoiceItem()
      .setTitle(`T${n} Japanese`)
      .setHelpText('B: is any Japanese writing still visible?')
      .setChoiceValues(['Yes', 'No'])
      .setRequired(true);
  });

  const sheet = SpreadsheetApp.create(FORM_TITLE + ' (responses)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, sheet.getId());
  Logger.log('Edit the form:   ' + form.getEditUrl());
  Logger.log('Send to raters:  ' + form.getPublishedUrl());
  Logger.log('Responses sheet: ' + sheet.getUrl());
}
