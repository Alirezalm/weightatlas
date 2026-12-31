/** The local server answers only with the token from the link that the command line prints. */
import { join } from 'node:path';
import { expect, model, rms, section, test } from './app.ts';
import { writeModel } from './serve.ts';

const NO_ACCESS = 'No access to this machine. Open the link that Weight Atlas printed in the terminal.';
const only = async (folder: string) => {
  await writeModel(join(folder, 'only'), 1);
  return [folder];
};

test('the token leaves the address, and the page keeps its access', async ({ page, serve }) => {
  const s = await serve(only),
    home = new URL('/', s.link).href;
  // The rest of the address says what the page shows.
  await page.goto(`${s.link}&p=hardware`);
  await expect(page).toHaveURL(`${home}#p=hardware`);
  await expect(page).toHaveTitle('Hardware · Weight Atlas');
  await page.reload();
  await expect(page).toHaveTitle('Hardware · Weight Atlas');
  await section(page, 'Models').click();
  await expect(page).toHaveURL(home);
  await model(page, 'only').click();
  await expect(await rms(page)).toHaveText('1');
  await expect(page).not.toHaveURL(/token/);
});

test('without the token the page says what to do, and the link helps in the same tab', async ({ page, serve }) => {
  const s = await serve(only);
  // Not `page`, because that one reports every error.
  const tab = await page.context().newPage();
  for (const address of [new URL('/', s.link).href, new URL('/#token=old', s.link).href]) {
    await tab.goto(address);
    await expect(tab.getByRole('alert')).toHaveText(NO_ACCESS);
    await expect(model(tab, 'only')).toHaveCount(0);
    for (const name of ['Hardware', 'Serving']) {
      await section(tab, name).click();
      // The page before this one says the same, so wait until it is gone.
      await expect(tab).toHaveTitle(`${name} · Weight Atlas`);
      await expect(tab.getByRole('alert')).toContainText(NO_ACCESS);
    }
    await expect(tab.locator('.page-host')).not.toContainText(NO_ACCESS);
    await tab.getByRole('button', { name: 'Connect' }).click();
    await expect(tab.locator('.page-host')).toContainText(NO_ACCESS);
    await section(tab, 'Models').click();
    // Only the part after "#" is new, so the browser does not load the page again by itself.
    await tab.goto(s.link);
    await model(tab, 'only').click();
    await expect(await rms(tab)).toHaveText('1');
  }
});

test('a link is not lost when the page draws at the same moment', async ({ page, serve }) => {
  const s = await serve(only);
  // Not `page`, because that one reports every error.
  const tab = await page.context().newPage();
  await tab.goto(new URL('/', s.link).href);
  await expect(tab.getByRole('alert')).toHaveText(NO_ACCESS);
  // Every drawing writes the address, and the browser reports a new address only a moment later. During a scan the page
  // draws all the time, so a drawing can come in between.
  await tab.evaluate(link => {
    const draw = () => document.querySelector<HTMLElement>('[data-section=models]')!.click();
    requestAnimationFrame(() =>
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          location.href = link;
        });
        draw();
        setInterval(draw, 5);
      }),
    );
  }, `${s.link}&p=hardware`);
  await expect(tab).toHaveTitle('Hardware · Weight Atlas');
  await expect(tab.getByRole('alert')).toHaveCount(0);
  await section(tab, 'Models').click();
  await expect(model(tab, 'only')).toHaveCount(1);
});
