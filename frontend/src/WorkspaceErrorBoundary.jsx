import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'

export function describeWorkspacePageError(error) {
  const message = typeof error?.message === 'string' ? error.message.trim() : ''
  return message || '页面组件渲染失败，未提供错误详情。'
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

  render() {
    if (this.state.error) {
      return <WorkspacePageErrorFallback
        error={this.state.error}
        onRetry={this.retry}
        onHome={this.props.onHome}
      />
    }
    return this.props.children
  }
}
