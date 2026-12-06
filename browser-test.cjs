const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME_BIN || undefined,headless:true,args:['--disable-gpu']});
  try {
    const page=await browser.newPage();
    const external=new Set();
    await page.route('**/*',async route=>{
      const host=new URL(route.request().url()).hostname;
      if (host && host!=='127.0.0.1') {external.add(host);return route.abort();}
      return route.continue();
    });
    await page.goto('http://127.0.0.1:8080/',{waitUntil:'networkidle'});
    console.log('Title:',await page.title());
    console.log('Page:',(await page.locator('body').innerText()).slice(0,1000));
    const field=page.locator('textarea:visible,[contenteditable="true"]:visible').first();
    await field.fill('What is 27 times 14? Reply with just the answer.');
    const completion = page.waitForResponse(r => r.url().includes('/chat/completions') && r.ok(), {timeout:90000});
    await field.press('Enter');
    await (await completion).finished();
    await page.locator('.chat-message-assistant').getByText(/\b378\b/).last().waitFor({timeout:30000});
    console.log('Chat answer visible: 378. External requests blocked:',Array.from(external));
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
