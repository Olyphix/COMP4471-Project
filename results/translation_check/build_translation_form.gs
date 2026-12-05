/**
 * Builds the translator-check Google Form from x001.jpg ... in a Drive folder.
 * Made by trans_check.py build (the word lists below come from key.csv, in the order shown
 * to raters; which word came from which translator is NOT in this file).
 *
 * 1. Upload all xNNN.jpg images to a Google Drive folder.
 * 2. Paste that folder's ID below (the part after /folders/ in its URL).
 * 3. Run buildForm() and approve the permissions prompt.
 * 4. Open the Execution log for the edit link, the link to send out, and the responses sheet.
 * 5. When done: in the responses sheet, File > Download > CSV, save it as responses.csv
 *    next to key.csv, then run: python trans_check.py analyze --dir <that folder>
 */

const FOLDER_ID = 'PASTE_FOLDER_ID_HERE';
const FORM_TITLE = 'Choosing English sound effects for manga';

const DESCRIPTION =
  'An English edition of a manga replaces each Japanese sound effect with an English one, ' +
  'drawn in the same place. Each image shows one Japanese sound effect outlined in red: first ' +
  'its panel, then the whole page below it for the story context. Below it are one or two English words that ' +
  'could replace it.\n\n' +
  'For each word: could an English edition reasonably letter this word here? Judge whether ' +
  'it fits what is happening in the scene (the sound, action or feeling), not the spelling ' +
  'style: BOOM and BOOOM count as the same choice.\n\n' +
  'When there are two words, also say which one fits the scene better, or that they are about ' +
  'the same.\n\n' +
  'The Japanese is given for those who read it; you do not need to. ' +
  'Takes about 15-20 minutes. Please do not discuss the answers with anyone.';

const ITEMS = [
 {
  "n": 1,
  "ja": "どおーん",
  "w1": "KA-BOOM",
  "w2": "BOOOM"
 },
 {
  "n": 2,
  "ja": "ガゴオオ",
  "w1": "RUMBLE",
  "w2": "GROOOAR"
 },
 {
  "n": 3,
  "ja": "しゅわわわわわ",
  "w1": "SIZZLE",
  "w2": "FSSSSH"
 },
 {
  "n": 4,
  "ja": "ガーッハハハ",
  "w1": "GAHAHAHA",
  "w2": "BWAHAHA"
 },
 {
  "n": 5,
  "ja": "ズダァアン",
  "w1": "KA-THOOM",
  "w2": "WHAM"
 },
 {
  "n": 6,
  "ja": "パァア~ン",
  "w1": "KA-BOOM",
  "w2": "BAAAANG"
 },
 {
  "n": 7,
  "ja": "パァン",
  "w1": "SMACK",
  "w2": "BANG"
 },
 {
  "n": 8,
  "ja": "ズアアー・",
  "w1": "ZWAAAH",
  "w2": "FWOOSH"
 },
 {
  "n": 9,
  "ja": "ウァンン",
  "w1": "WAAHN",
  "w2": "VROOOOM"
 },
 {
  "n": 10,
  "ja": "ドギャ",
  "w1": "KRAK",
  "w2": "VROOOM"
 },
 {
  "n": 11,
  "ja": "ぶらり",
  "w1": "DANGLE",
  "w2": "STROLL"
 },
 {
  "n": 12,
  "ja": "キキキキキ",
  "w1": "SCREECH",
  "w2": "SKREEEE"
 },
 {
  "n": 13,
  "ja": "ザバァァ・・・",
  "w1": "SPLAAASH",
  "w2": "SPLASH"
 },
 {
  "n": 14,
  "ja": "ウワァァアァァアッ",
  "w1": "WAAAAAH",
  "w2": "ROAAAR"
 },
 {
  "n": 15,
  "ja": "ザシュ",
  "w1": "SLASH",
  "w2": ""
 },
 {
  "n": 16,
  "ja": "バタ",
  "w1": "CHOP",
  "w2": "THUD"
 },
 {
  "n": 17,
  "ja": "ビュッ",
  "w1": "SWOOSH",
  "w2": "WHOOSH"
 },
 {
  "n": 18,
  "ja": "バギャ",
  "w1": "KRAK",
  "w2": "CRUNCH"
 },
 {
  "n": 19,
  "ja": "ゴゴゴゴゴ",
  "w1": "RUMBLE",
  "w2": ""
 },
 {
  "n": 20,
  "ja": "ドーン",
  "w1": "KA-BOOM",
  "w2": "BOOOM"
 },
 {
  "n": 21,
  "ja": "バキィ",
  "w1": "CRAAACK",
  "w2": "CRACK"
 },
 {
  "n": 22,
  "ja": "ゴッ",
  "w1": "WHAM",
  "w2": "ROAR"
 },
 {
  "n": 23,
  "ja": "ドドド",
  "w1": "RUMBLE",
  "w2": ""
 },
 {
  "n": 24,
  "ja": "ズザザザー",
  "w1": "SKRRRRSH",
  "w2": "SKRRRCH"
 },
 {
  "n": 25,
  "ja": "バシッ☆",
  "w1": "CRACK",
  "w2": "WHAP"
 },
 {
  "n": 26,
  "ja": "タン",
  "w1": "TAP",
  "w2": "STEP"
 },
 {
  "n": 27,
  "ja": "ワー",
  "w1": "WAAAH",
  "w2": "CHEER"
 },
 {
  "n": 28,
  "ja": "ピッ",
  "w1": "BEEP",
  "w2": "PING"
 },
 {
  "n": 29,
  "ja": "ドガアアアア",
  "w1": "KABOOOOM",
  "w2": "KA-BOOM"
 },
 {
  "n": 30,
  "ja": "グクアアァーー",
  "w1": "ROAAAR",
  "w2": "GRAAAAH"
 },
 {
  "n": 31,
  "ja": "バァン",
  "w1": "BAAANG",
  "w2": "BAM"
 },
 {
  "n": 32,
  "ja": "パアアアアン",
  "w1": "VROOOM",
  "w2": "BAAAAANG"
 },
 {
  "n": 33,
  "ja": "ビリビリ",
  "w1": "ZZZT",
  "w2": "RIIIP"
 },
 {
  "n": 34,
  "ja": "バキッ",
  "w1": "CRACK",
  "w2": ""
 },
 {
  "n": 35,
  "ja": "バッシャアアアン",
  "w1": "SPLAAASH",
  "w2": "SPLAAAASH"
 },
 {
  "n": 36,
  "ja": "ギュオン!",
  "w1": "VROOM",
  "w2": "THRUM"
 },
 {
  "n": 37,
  "ja": "ガシャアア",
  "w1": "CRAAASH",
  "w2": "SMASH"
 },
 {
  "n": 38,
  "ja": "ガシュガシュガシュ",
  "w1": "CHOMP",
  "w2": "CLATTER"
 },
 {
  "n": 39,
  "ja": "ドーン",
  "w1": "THOOM",
  "w2": "BOOOM"
 },
 {
  "n": 40,
  "ja": "ザッ",
  "w1": "SHF",
  "w2": "SWISH"
 },
 {
  "n": 41,
  "ja": "うわああああ",
  "w1": "WAAAH",
  "w2": "WAAAAAH"
 },
 {
  "n": 42,
  "ja": "パアアアン",
  "w1": "BRAAAP",
  "w2": "BAAAANG"
 },
 {
  "n": 43,
  "ja": "ア",
  "w1": "AH",
  "w2": "WAIL"
 },
 {
  "n": 44,
  "ja": "ズガガーン",
  "w1": "KABOOM",
  "w2": "KA-BOOOM"
 },
 {
  "n": 45,
  "ja": "デーン!!!",
  "w1": "TA-DAAA",
  "w2": "CRASH"
 },
 {
  "n": 46,
  "ja": "パパーッ",
  "w1": "HONK",
  "w2": ""
 },
 {
  "n": 47,
  "ja": "オオー!",
  "w1": "ROAAAR",
  "w2": "OOOH"
 },
 {
  "n": 48,
  "ja": "グオッ",
  "w1": "VROOM",
  "w2": "GROAR"
 },
 {
  "n": 49,
  "ja": "ドスウン",
  "w1": "THOOOMP",
  "w2": "KA-THUD"
 },
 {
  "n": 50,
  "ja": "ドドドド",
  "w1": "THUMP",
  "w2": "RUMBLE"
 }
];

function buildForm() {
  const blobs = {};
  const it = DriveApp.getFolderById(FOLDER_ID).getFiles();
  while (it.hasNext()) {
    const f = it.next();
    const m = f.getName().match(/^x(\d+)\.jpe?g$/i);
    if (m) blobs[parseInt(m[1], 10)] = f.getBlob();
  }
  const missing = ITEMS.filter(x => !blobs[x.n]).map(x => x.n);
  if (missing.length) throw new Error('Missing images in the folder for items: ' + missing.join(', '));

  const form = FormApp.create(FORM_TITLE)
    .setDescription(DESCRIPTION)
    .setCollectEmail(false);
  form.addTextItem().setTitle('Your name or initials').setRequired(true);

  ITEMS.forEach((x, i) => {
    form.addSectionHeaderItem().setTitle(`Sound effect ${i + 1} of ${ITEMS.length}`);  // same page, no Next button
    form.addImageItem()
      .setTitle(`Japanese: ${x.ja}`)
      .setImage(blobs[x.n])
      .setWidth(740)
      .setAlignment(FormApp.Alignment.CENTER);
    // Titles "X<n> ..." become the response columns read by trans_check.py analyze.
    const two = !!x.w2;
    form.addMultipleChoiceItem()
      .setTitle(`X${x.n} word 1 OK`)
      .setHelpText(`${two ? 'Word 1' : 'Word'}: ${x.w1}  -  could an English edition reasonably letter this here?`)
      .setChoiceValues(['Yes', 'No'])
      .setRequired(true);
    if (two) {
      form.addMultipleChoiceItem()
        .setTitle(`X${x.n} word 2 OK`)
        .setHelpText(`Word 2: ${x.w2}  -  could an English edition reasonably letter this here?`)
        .setChoiceValues(['Yes', 'No'])
        .setRequired(true);
      form.addMultipleChoiceItem()
        .setTitle(`X${x.n} better`)
        .setHelpText(`Which fits the scene better?  Word 1: ${x.w1}   Word 2: ${x.w2}`)
        .setChoiceValues(['Word 1 fits better', 'Word 2 fits better', 'About the same'])
        .setRequired(true);
    }
  });

  Logger.log('Edit:      ' + form.getEditUrl());
  Logger.log('Send out:  ' + form.getPublishedUrl());
  const ss = SpreadsheetApp.create(FORM_TITLE + ' (responses)');
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());
  Logger.log('Responses: ' + ss.getUrl());
}
