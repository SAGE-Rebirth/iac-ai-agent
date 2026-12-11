import { createCssVariablesTheme, createHighlighterCore, type ThemedToken } from 'shiki/core'
import { createJavaScriptRegexEngine } from 'shiki/engine/javascript'

// Token colours come from styles.css, so code follows the theme without highlighting again.
const theme = createCssVariablesTheme({ name: 'plan', variablePrefix: '--code-' })
const highlighter = createHighlighterCore({
  themes: [theme],
  langs: [import('shiki/langs/hcl.mjs'), import('shiki/langs/yaml.mjs')],
  engine: createJavaScriptRegexEngine(),
})

export async function tokenize(code: string, path: string): Promise<ThemedToken[][]> {
  const lang = path.endsWith('.tf') ? 'hcl' : 'yaml'
  return (await highlighter).codeToTokens(code, { lang, theme: 'plan' }).tokens
}
