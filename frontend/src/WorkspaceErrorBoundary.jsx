import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'

function safeErrorName(error) {
  const name = typeof error?.name === 'string' ? error.name.trim() : ''
  return /^[A-Za-z][A-Za-z0-9]{0,39}$/.test(name) ? name : 'Error'
}

// Never surface raw exception messages or stacks: they can carry request
// payloads, credentials, or server internals. Keep the details in the console.
export function describeWorkspacePageError(error) {
  return `页面渲染遇到意外错误（${safeErrorName(error)}）。可重试当前页面，或返回工作台继续操作。`
}

export function WorkspacePageContent({ renderPage }) {
  return renderPage()
}

export function WorkspacePageErrorFallback({ error, onRetry, onHome }) {
  return <section className="panel workspace-error-panel" role="alert">
    <div className="panel-heading">
      <div>
        <h2>页面内容无法显示</h2>
        <p>当前页面渲染失败，工作区导航仍可使用。请重试当前页面，或返回工作台继续操作。</p>
      </div>
    </div>
    <Callout variant="danger" title="页面渲染错误" description={describeWorkspacePageError(error)} />
    <div className="workspace-error-actions">
      {onRetry && <Button type="button" variant="primary" size="small" onClick={onRetry}>重试当前页面</Button>}
      {onHome && <Button type="button" variant="secondary" size="small" onClick={onHome}>返回工作台</Button>}
    </div>
  </section>
}

export class WorkspacePageErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error('工作区页面渲染失败', error, info?.componentStack ?? '')
  }

  retry = () => {
    this.setState({ error: null })
  }

  home = () => {
    this.props.onHome?.()
    this.retry()
  }

  render() {
    if (this.state.error) {
      return <WorkspacePageErrorFallback
        error={this.state.error}
        onRetry={this.retry}
        onHome={this.props.onHome ? this.home : undefined}
      />
    }
    return this.props.children
  }
}

export function WorkspaceRootErrorFallback({ error, onRetry, onHome, onLogout }) {
  return <div className="auth-gate workspace-root-error">
    <section className="panel workspace-error-panel" role="alert">
      <div className="panel-heading">
        <div>
          <h2>工作区无法加载</h2>
          <p>界面遇到意外错误。你可以重试加载、返回工作台，或退出当前登录后重新进入。</p>
        </div>
      </div>
      <Callout variant="danger" title="界面渲染错误" description={describeWorkspacePageError(error)} />
      <div className="workspace-error-actions">
        {onRetry && <Button type="button" variant="primary" size="small" onClick={onRetry}>重试加载</Button>}
        {onHome && <Button type="button" variant="secondary" size="small" onClick={onHome}>返回工作台</Button>}
        {onLogout && <Button type="button" variant="tertiary" size="small" onClick={onLogout}>退出登录</Button>}
      </div>
    </section>
  </div>
}

export class WorkspaceRootErrorBoundary extends React.Component {
  constructor(props) {
    super(props)
    this.state = { error: null }
  }

  static getDerivedStateFromError(error) {
    return { error }
  }

  componentDidCatch(error, info) {
    console.error('工作区渲染失败', error, info?.componentStack ?? '')
  }

  retry = () => {
    this.setState({ error: null })
  }

  home = () => {
    this.props.onHome?.()
    this.retry()
  }

  logout = () => {
    this.props.onLogout?.()
    this.retry()
  }

  render() {
    if (this.state.error) {
      return <WorkspaceRootErrorFallback
        error={this.state.error}
        onRetry={this.retry}
        onHome={this.props.onHome ? this.home : undefined}
        onLogout={this.props.onLogout ? this.logout : undefined}
      />
    }
    return this.props.children
  }
}
