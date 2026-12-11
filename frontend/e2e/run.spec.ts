import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import { mkdirSync } from 'node:fs'

const shots = process.env.SCREENSHOTS
if (shots) mkdirSync(shots, { recursive: true })

async function inspect(page: Page, name: string) {
  for (const theme of ['light', 'dark']) {
    await page.evaluate((t) => { document.documentElement.dataset.theme = t }, theme)
    await page.waitForTimeout(250) // let colour transitions settle before measuring contrast
    const { violations } = await new AxeBuilder({ page }).analyze()
    expect(violations.map((v) => `${name} ${theme}: ${v.id} ${v.nodes[0]?.html}`)).toEqual([])
    if (shots) await page.screenshot({ path: `${shots}/${name}-${theme}.png`, fullPage: true })
  }
  await page.evaluate(() => { document.documentElement.dataset.theme = 'light' })
}

async function noSidewaysScroll(page: Page) {
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0)
}

test('describe, approve, watch a repair, and download validated code', async ({ page }) => {
  const problems: string[] = []
  page.on('pageerror', (e) => problems.push(e.message))
  page.on('console', (m) => { if (m.type() === 'error' && !m.text().includes('401')) problems.push(m.text()) })

  await page.goto('/')
  await expect(page.getByText("isn't encrypted at rest")).toBeVisible()
  await page.waitForTimeout(1000)
  await inspect(page, '1-welcome')
  await page.getByLabel('Email').fill(`e2e-${Date.now()}@example.com`)
  await page.getByLabel('Password').fill('a-long-test-password')
  await page.getByRole('button', { name: 'Create account' }).click()

  await expect(page.getByText('Demo mode.')).toBeVisible()
  await inspect(page, '2-home')
  await page.getByRole('button', { name: 'Start planning' }).click()

  await expect(page.getByRole('heading', { name: '2 questions before the plan' })).toBeVisible()
  await inspect(page, '3-questions')
  await page.getByLabel('35 days').check()
  await page.getByRole('button', { name: 'Save answers and design the plan' }).click()

  await expect(page.getByRole('heading', { name: 'Approve this plan?' })).toBeVisible()
  await expect(page.getByRole('tab', { name: 'Code' })).toBeHidden()
  await inspect(page, '4-approval')

  // A reload loses nothing: the activity is replayed from the stored log.
  await page.reload()
  await expect(page.getByText('Questions answered')).toBeVisible()
  await page.getByRole('button', { name: 'Approve plan' }).click()

  await expect(page.locator('.run-head').getByText('Validated')).toBeVisible({ timeout: 150_000 })
  await expect(page.getByText('13 of 13')).toBeVisible()

  // Revision 0 shows what the validators caught, pinned to the resource and the line.
  await page.getByLabel('Revision').selectOption('0')
  await expect(page.locator('.cloud')).toHaveCount(5)
  await page.getByRole('button', { name: /Orders database aws_db_instance, 1 error/ }).press('Enter')
  await inspect(page, '5-marked-up')
  await page.locator('.inspector').getByRole('button', { name: 'Show in code' }).click()
  await expect(page.locator('.pin.error').filter({ hasText: 'securely encrypted at rest' })).toBeVisible()
  await inspect(page, '6-code')

  await page.getByLabel('Revision').selectOption('1')
  await expect(page.locator('.line.added').filter({ hasText: 'storage_encrypted' })).toBeVisible()
  await inspect(page, '7-diff')
  await page.getByRole('tab', { name: 'Checks' }).click()
  await inspect(page, '8-checks')
  await page.getByRole('tab', { name: 'Review' }).click()
  await inspect(page, '9-review')

  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Download code' }).click()
  await (await download).saveAs('test-results/bundle.zip')

  await page.setViewportSize({ width: 390, height: 844 })
  for (const tab of ['Plan', 'Code', 'Checks']) {
    await page.getByRole('tab', { name: tab }).click()
    await noSidewaysScroll(page)
    if (shots) await page.screenshot({ path: `${shots}/phone-${tab.toLowerCase()}.png` })
  }
  for (const path of ['/', '/connections', '/usage']) {
    await page.goto(path)
    await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
    await noSidewaysScroll(page)
  }
  await page.setViewportSize({ width: 1280, height: 800 })
  await inspect(page, '10-usage')
  await page.getByRole('link', { name: 'Connections' }).click()
  await page.locator('form.add').filter({ hasText: 'Region' }).getByLabel('Name').fill('Production')
  await page.getByRole('button', { name: 'Add AWS' }).click()
  await expect(page.getByText('Download the role template')).toBeVisible()
  await inspect(page, '11-connections')
  await page.getByRole('button', { name: 'Sign out' }).click()
  await expect(page.getByRole('button', { name: 'Create account' })).toBeVisible()
  expect(problems).toEqual([])
})
